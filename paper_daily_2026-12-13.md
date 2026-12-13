# Paper Daily - 2026-12-13

## 检索与去重记录

- 已强制读取根目录下全部已发现的日期版 `paper_daily_*.md`：`paper_daily_2026-06-12.md`、`paper_daily_2026-06-25.md`、`paper_daily_2026-06-26.md`、`paper_daily_2026-07-13.md`、`paper_daily_2026-07-19.md`、`paper_daily_2026-07-26.md`、`paper_daily_2026-07-27.md`、`paper_daily_2026-08-02.md`、`paper_daily_2026-08-22.md`、`paper_daily_2026-08-23.md`、`paper_daily_2026-08-24.md`、`paper_daily_2026-08-25.md`、`paper_daily_2026-09-11.md`、`paper_daily_2026-09-13.md`、`paper_daily_2026-09-14.md`、`paper_daily_2026-09-15.md`、`paper_daily_2026-09-16.md`、`paper_daily_2026-09-17.md`、`paper_daily_2026-09-18.md`、`paper_daily_2026-09-21.md`、`paper_daily_2026-09-22.md`、`paper_daily_2026-09-24.md`、`paper_daily_2026-09-25.md`、`paper_daily_2026-09-26.md`、`paper_daily_2026-09-27.md`、`paper_daily_2026-09-29.md`、`paper_daily_2026-10-13.md`、`paper_daily_2026-10-14.md`、`paper_daily_2026-12-08.md`、`paper_daily_2026-12-09.md`、`paper_daily_2026-12-12.md`；同时用标题检索和尾部读取补查兼容入口 `paper_daily.md`，并读取自动化记忆中的补充黑名单。
- 本次黑名单覆盖历史已总结标题，包括但不限于：`Adaptive Time Encoding for Irregular Multivariate Time-Series Classification`、`FlowPath: Learning Data-Driven Manifolds with Invertible Flows for Robust Irregularly-sampled Time Series Classification`、`One-Step Graph-Structured Neural Flows for Irregular Multivariate Time Series Classification`、`PYRREGULAR: A Unified Framework for Irregular Time Series, with Classification Benchmarks`、`MILM: Large Language Models for Multimodal Irregular Time Series with Informative Sampling`、`Rotary Masked Autoencoders are Versatile Learners`、`No Imputation Needed: A Switch Approach to Irregularly Sampled Time Series`、`TimeCHEAT: A Channel Harmony Strategy for Irregularly Sampled Multivariate Time Series Analysis`、`INTERVenE: Temporal-Abstraction-Interval Based Transformers for Short-Horizon Medical Event Prediction`、`Structured Linear CDEs: Maximally Expressive and Parallel-in-Time Sequence Models`、`TANDEM: Temporal Attention-guided Neural Differential Equations for Missingness in Time Series Classification`、`Domain Generalization under Sampling Pattern Shifts in Irregular Time Series`、`MASCIT: A Mask-Aware State Space Classifier for Naturally Irregular Time Series`、`LogSig-SSM: Time-Series Modelling with Multi-Scale Log-Signature Compression for State-Space Models`、`Measurement-Triggered Channel Memories for Irregularly Sampled Clinical and Wearable Time Series`、`Clinical Irregular Time-Series Classification via OPERA: Observation-Process Encoding and Residual Adaptation` 与 `Neural Belief-State Filtering with Cross-Variable Coupling for Irregular Time Series` 等全部已展开总结论文；同时排除自动化记忆中记录但未单独成日期文件的 `LERD`、`WIPSNet`、`NOAH`、`Auditing Black-Box Trends`、`Pretraining EHR Foundation Models with Patient-Aware Sampling`、`Missingness-Aware Conformal Prediction Under Cross-Hospital Distribution Shift`、`TreeText-CTS/STEP-CTS` 等已覆盖或实质重叠工作。
- 检索范围：近 3-7 个月内围绕 irregular sampled / asynchronous / irregular multivariate time series classification / medical time-series classification / sampling-policy shift 的 NeurIPS 2026 页面、ICLR 2027 OpenReview/acceptodds 索引、arXiv、代码页和论文索引。
- 已排除全部黑名单论文；同时排除 `OPERA`、`NBSF`、`MILM`、`PRISM`、`MASCIT`、`LogSig-SSM`、`Measurement-Triggered Channel Memories`、`STEP-CTS/TreeText-CTS` 等已总结、实质重叠或已由历史日报点名排除的候选。严格的“近月已录用顶会正会 + 直接 clinical IMTS 分类”新增命中仍稀缺；本次保留 2 篇未作为历史展开总结的新跟踪对象：`TIDES` 是 NeurIPS 2026 Poster，核心是让 selective SSM 原生保留物理时间间隔，从而处理不规则时间戳并覆盖 UEA 分类与原生不规则数据；`HeteroNet` 是 ICLR 2027 under-review 索引页状态，直接面向 irregular multivariate time series 的多任务分析，其中包含分类任务，因其 observation/transition/variate token 设计对 Sampling-Policy Shift 的状态-政策 token 审计有参考价值。`HeteroNet` 当前不能按已录用顶会结论使用。

## 1. TIDES: Implicit Time-Awareness in Selective State Space Models

- 会议：NeurIPS 2026 Poster
- 作者：Taylan Soydan, Miguel A. Bessa, Dirk Mohr, Rui Barreira
- 官方页：https://neurips.cc/virtual/2026/loc/paris/poster/150579
- 论文：https://arxiv.org/html/2605.09742v3
- 代码：https://github.com/TaylanSoydan/TIDES
- 关键词：irregular timestamps, selective state-space models, physical time gaps, UEA time-series classification, natively irregular datasets, sampling interval extrapolation

### 场景、任务与核心难点

TIDES 面向不规则时间戳下的通用序列建模与分类。论文的动机很清楚：真实医疗、可穿戴、金融、天文和工业序列很少是等间隔网格，观测之间的物理时间间隔 `Delta` 本身决定状态如何衰减、保持或振荡。它的实验覆盖 UEA time-series classification、Physiome ODE regression，以及天文、农业、神经形态传感、气候事件等 8 个原生不规则数据集；因此它不是临床 IMTS 专用分类器，但直接处理“分类主干如何理解非均匀采样间隔”这个基础问题。

核心难点来自 SSM 两条路线的冲突。连续时间 SSM/S5 让离散化步长等于真实物理间隔 `Delta`，因此天然处理不规则采样，但状态转移是线性时不变的，单个 token 的上下文选择性较弱。Mamba 这类 selective SSM 通过让离散化步长 `tilde{Delta}` 成为输入的函数获得强表达力，但这个 `tilde{Delta}` 不再等于真实采样间隔；真实时间只能被拼成额外特征，模型需要自己学会外推时间间隔，论文的 Fading Flash 诊断任务显示这种外推并不可靠。

TIDES 的设计是把选择性从离散化步长挪到连续时间生成器中：保留 `tilde{Delta} = Delta`，让真实时间只通过状态离散化进入模型；同时使每个 token 的衰减率 `Re(Lambda)`、输入投影 `B` 和输出投影 `C` 依赖当前输入，保持选择性；振荡频率 `Im(Lambda)` 则保持静态，避免每个 token 都重定义自己的时间基。这样模型既保留了物理时间语义，又不退回线性时不变状态更新。论文报告 TIDES 在 UEA 分类和 Physiome-ODE 上取得最佳平均 rank，并在 8 个原生不规则数据集中有 6 个匹配或超过参考 baseline。

### 审稿人视角：价值与不足

最有价值的思想是把“不规则时间戳到底应该进入 SSM 的哪里”说清楚。很多方法把 `delta-t` 当作普通输入特征，或者让模型用 learnable gate 自己解释时间；TIDES 明确要求真实间隔必须保留物理含义，同时把输入依赖性放到衰减率和读写投影上。这是一个比“再加一个时间 embedding”更干净的归纳偏置，也能解释为什么 Mamba 式选择性在规则序列上强，但在训练外 `Delta` 外推时可能失效。对审稿人而言，Fading Flash 这种把“输入依赖”和“时间间隔外推”拆开的诊断任务尤其有价值，因为它揭示了现有 SSM 的结构性失败模式，而不仅是报告一个 benchmark 平均值。

不足在于，TIDES 主要是通用 SSM 架构论文，不是专门针对 ICU/EHR 的 MNAR observation process。它保留了物理时间间隔，但没有显式区分“病程真实经过了多久”和“医院/设备为什么隔这么久才观测”。在临床场景中，同样的长间隔可能意味着患者稳定、资源限制、科室流程不同或测量遗漏；TIDES 会把 `Delta` 正确用于状态传播，却不会自动判断这个 `Delta` 是 patient-state clock 还是 policy clock。另一个限制是，分类证据主要来自 UEA 和多领域原生不规则数据，尚缺跨医院采样协议、告警后密集采样或变量联测规则改变下的系统测试。

### 对 Sampling-Policy Shift 的启发

TIDES 对 Sampling-Policy Shift 的横向启发是：解决策略偏移时，不能把时间间隔简单当成一个可学习输入特征；至少应保证模型内部有一条保留物理时间含义的状态传播路径。若采样政策改变导致 `Delta` 分布外推，Mamba 式 learned step gate 可能把训练医院的采样节律学成状态更新规则；TIDES 的 `tilde{Delta}=Delta` 约束为这种外推提供了更稳的结构基础。

纵向深化上，可以把 TIDES 改造成 state-policy dual SSM。state SSM 使用真实 `Delta` 建模跨采样政策稳定的病程连续时间传播；policy SSM 则接收 mask、变量可见性、采样密度、联测结构和医院/设备上下文，解释为何这些 `Delta` 出现。训练时对同一潜在轨迹生成多种 observation policy，约束 state hidden state、分类 logits 和关键衰减模态保持一致，同时允许 policy hidden state 预测采样制度。评估时除 AUROC/AUPRC 外，还应报告 `Delta` OOD drift、state-mode decay stability、policy-only classifier performance 和反事实采样下 logit drift。这样能把 TIDES 的“物理时间感知 SSM”推进到“病程时间与观测政策时间分离”的非规则采样分类主干。

## 2. Heterogeneous Pattern Representation and Interaction for General Irregular Multivariate Time Series Analysis

- 方法名：HeteroNet
- 会议/状态：ICLR 2027 under-review 索引页；尚未确认录用
- 作者：当前可检索索引页未披露
- 索引页：https://acceptodds.com/papers/iclr2027-26508
- 关键词：irregular multivariate time series, asynchronous observations, heterogeneous pattern tokenization, sparse pattern tokenization, classification / interpolation / extrapolation / TPP / generation

### 场景、任务与核心难点

HeteroNet 面向 irregular multivariate time series (IMTS) 的通用分析任务，覆盖分类、插值、外推、temporal point process modeling 和生成等五类任务。它关注的输入形态正是异步多变量观测：不同变量有不同采样时间，序列内部存在 uneven sampling intervals，变量之间存在 inter-series asynchrony，且缺失和观测时间本身可能改变局部模式的含义。对分类任务而言，模型需要在这些异步观测中提取序列级类别相关模式，而不强行把所有变量对齐到统一网格。

论文的核心难点是：单一 token 表示往往无法同时表达“当前观测是什么”“间隔期间发生了什么变化”“某个变量长期历史是什么样”。HeteroNet 因此把 IMTS 的模式拆成几类互补表示。Observation Encoding 将每个观测的值、时间戳、elapsed interval 和变量身份嵌入，保留单次观测的局部时间上下文；Sparse Pattern Tokenization 进一步构造最近状态、跨较大间隔的变化 token，以及每个变量的 profile / history statistics；Pattern Interaction 用 Transformer 让这些 observation、transition 和 variate-level tokens 交互；最后 Kernel Fusion 将结果与所有观测的 temporal kernel summaries 融合。索引页 review summary 称其在 15 个数据集、5 个任务、40 个 baseline 上报告了最优平均表现。

### 审稿人视角：价值与不足

最有价值的思想是把 IMTS 的异质模式显式拆出来，而不是只把 `(time, variable, value)` token 丢进一个通用注意力层。对审稿人而言，recent state、elapsed-interval transition、variate profile 和 kernel summary 这些 token 类型提供了可审计的中间结构：我们可以观察模型到底依赖真实观测值、长间隔变化、变量级长期统计，还是全局核平滑摘要。对于 Sampling-Policy Shift 研究，这种可拆分 tokenization 比完全黑箱的 event Transformer 更容易定位策略泄漏入口。

不足也很明显。首先，HeteroNet 当前只是 ICLR 2027 under-review，不能当作已录用顶会结论。其次，reviewer 对其“general pattern machine”主张和技术新颖性提出了较强质疑：许多组件类似已有时间嵌入、SeFT/mTAN/Latent ODE/IPN 式思想或手工统计，Pattern Interaction 主要是标准 Transformer，Kernel Fusion 与 RBF/IPN 风格摘要接近。更关键的是，主文分类对比似乎没有充分覆盖一些强 IMTS 分类模型，如 Raindrop、Warpformer、mTAN、ContiFormer 等；因此当前证据更支持“这是一套覆盖面很广的 token/summary 组合”，不一定足以证明它是统一 IMTS pattern machine。

与采样策略相关的不足更值得注意。HeteroNet 的 transition tokens 会偏向大 elapsed interval，variate profile statistics 会直接吸收变量观测频率、缺测持续时间和统计摘要，Kernel Fusion 也会受到观测密度影响。如果训练环境中某些变量因为医院流程而更常被测，或某类患者因告警后密集采样而形成特殊 transition/profile token，HeteroNet 很可能把这些 policy-specific patterns 当成类别证据。论文目前主要报告多任务 benchmark 表现，没有系统拆分 patient-state signal 与 observation-policy signal。

### 对 Sampling-Policy Shift 的启发

HeteroNet 对 Sampling-Policy Shift 的横向启发在于：策略偏移可以在 tokenization 阶段就被显式分解和审计。Observation tokens 可能更接近当前状态证据；transition tokens 同时携带状态变化和观测间隔政策；variate profile / kernel summary tokens 则很容易携带变量可见性、采样密度和联测习惯。若一个分类器的高权重主要落在 transition/profile/kernel tokens，而这些 token 在跨医院或反事实采样下剧烈改变，就说明模型可能依赖 sampling-policy shortcut。

纵向深化上，可以把 HeteroNet 改造成 state-policy heterogeneous token machine。state token set 只编码跨采样政策稳定的观测值、趋势和变量生理语义；policy token set 单独编码 elapsed intervals、观测密度、变量可见性、profile statistics、kernel intensity 和联测结构。Pattern Interaction 分成 state-state、state-policy 和 policy-policy 三类边，分类主路径只读取 state-state 表示；policy 表示用于校准、拒识和偏移告警。训练时对同一潜在轨迹生成多种采样策略视图，要求 state tokens、state interactions 和 logits 稳定，同时允许 policy tokens 预测采样制度。这样能把 HeteroNet 的“异质模式表示”推进到“异质模式中哪些属于病程、哪些属于采样政策”的可审计非规则时序分类框架。
