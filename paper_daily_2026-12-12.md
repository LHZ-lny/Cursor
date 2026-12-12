# Paper Daily - 2026-12-12

## 检索与去重记录

- 已强制读取根目录下全部已发现的日期版 `paper_daily_*.md`：`paper_daily_2026-06-12.md`、`paper_daily_2026-06-25.md`、`paper_daily_2026-06-26.md`、`paper_daily_2026-07-13.md`、`paper_daily_2026-07-19.md`、`paper_daily_2026-07-26.md`、`paper_daily_2026-07-27.md`、`paper_daily_2026-08-02.md`、`paper_daily_2026-08-22.md`、`paper_daily_2026-08-23.md`、`paper_daily_2026-08-24.md`、`paper_daily_2026-08-25.md`、`paper_daily_2026-09-11.md`、`paper_daily_2026-09-13.md`、`paper_daily_2026-09-14.md`、`paper_daily_2026-09-15.md`、`paper_daily_2026-09-16.md`、`paper_daily_2026-09-17.md`、`paper_daily_2026-09-18.md`、`paper_daily_2026-09-21.md`、`paper_daily_2026-09-22.md`、`paper_daily_2026-09-24.md`、`paper_daily_2026-09-25.md`、`paper_daily_2026-09-26.md`、`paper_daily_2026-09-27.md`、`paper_daily_2026-09-29.md`、`paper_daily_2026-10-13.md`、`paper_daily_2026-10-14.md`、`paper_daily_2026-12-08.md`、`paper_daily_2026-12-09.md`；同时用标题级检索和尾部读取补查兼容入口 `paper_daily.md`，并读取自动化记忆中的补充黑名单。
- 本次黑名单覆盖历史已总结标题，包括但不限于：`Adaptive Time Encoding for Irregular Multivariate Time-Series Classification`、`FlowPath: Learning Data-Driven Manifolds with Invertible Flows for Robust Irregularly-sampled Time Series Classification`、`One-Step Graph-Structured Neural Flows for Irregular Multivariate Time Series Classification`、`PYRREGULAR: A Unified Framework for Irregular Time Series, with Classification Benchmarks`、`DBGL: Decay-aware Bipartite Graph Learning for Irregular Medical Time Series Classification`、`MILM: Large Language Models for Multimodal Irregular Time Series with Informative Sampling`、`Rotary Masked Autoencoders are Versatile Learners`、`No Imputation Needed: A Switch Approach to Irregularly Sampled Time Series`、`TimeCHEAT: A Channel Harmony Strategy for Irregularly Sampled Multivariate Time Series Analysis`、`INTERVenE: Temporal-Abstraction-Interval Based Transformers for Short-Horizon Medical Event Prediction`、`Structured Linear CDEs: Maximally Expressive and Parallel-in-Time Sequence Models`、`ReDiTT: Retrieval Augmented Conditional Diffusion Transformers for Asynchronous Time Series`、`ReTAMamba: Reliability-Aware Temporal Aggregation with Mamba for Irregular Clinical Time Series Prediction`、`TANDEM: Temporal Attention-guided Neural Differential Equations for Missingness in Time Series Classification`、`Domain Generalization under Sampling Pattern Shifts in Irregular Time Series`、`Causal Representation Learning from Multimodal Clinical Records under Non-Random Modality Missingness`、`A Time-Aware Bag-of-Receptive-Fields for Interpretable Irregular Time Series Classification`、`ChronoFlow: Hierarchical Flow Matching for Irregular Time Series Generation`、`MASCIT: A Mask-Aware State Space Classifier for Naturally Irregular Time Series`、`ALPHABET: A Laplace-Pole History Aggregator with Banked Exponential Transport`、`LogSig-SSM: Time-Series Modelling with Multi-Scale Log-Signature Compression for State-Space Models` 与 `Measurement-Triggered Channel Memories for Irregularly Sampled Clinical and Wearable Time Series` 等全部已总结论文；同时排除自动化记忆中记录但未单独成日期文件的 `LERD`、`WIPSNet`、`NOAH`、`Auditing Black-Box Trends`、`Pretraining EHR Foundation Models with Patient-Aware Sampling`、`Missingness-Aware Conformal Prediction Under Cross-Hospital Distribution Shift`、`TreeText-CTS` 等已覆盖工作。
- 检索范围：近 3-7 个月内围绕 irregular sampled / asynchronous / clinical irregular multivariate time series classification / informative missingness / observation-process modeling / sampling-policy shift 的 ICLR 2027 OpenReview/acceptodds 索引、NeurIPS/ICLR/ICML/AAAI 页面、arXiv 与论文索引。
- 已排除全部黑名单论文；同时排除 `A Statistical Approach for Modeling Irregular Multivariate Time Series with Missing Observations`（此前已明确标记为非顶会期刊来源）、`MILM`（已覆盖）、`MIST`（多模态临床时间序列但当前证据未能充分隔离 temporal interleaving 贡献）、`RosFormer`（主任务偏 forecasting/event prediction）、`ScaleIMTS`、`REA-DG`、`HeteroNet`、`AdvMissing-TSC` 与 `CISM` 等尚处 ICLR 2027 under-review/预印本且与本次主题不同程度相关的候选。严格的“近月已录用顶会正会 + 直接 IMTS 分类”新增命中仍非常稀缺；本次保留 2 篇未在黑名单中的新跟踪对象：`OPERA` 直接把临床 IMTS 的观测过程显式编码成可读监测描述符，并作为轻量 plug-in 适配多种 backbone；`NBSF` 则把不规则临床序列建模为连续-离散概率滤波，重点分析观测到一个变量时如何即时更新其他未观测变量的 belief。二者均为 ICLR 2027 under-review/索引页状态，当前不能按已录用顶会结论使用，但对 Sampling-Policy Shift 的状态-观测过程解耦有直接新增参考价值。

## 1. Clinical Irregular Time-Series Classification via OPERA: Observation-Process Encoding and Residual Adaptation

- 方法名：OPERA / Observation-Process Encoding and Residual Adaptation
- 会议/状态：ICLR 2027 under-review 索引页；尚未确认录用
- 作者：当前可检索索引页未披露
- 索引页：https://acceptodds.com/papers/iclr2027-17069
- 关键词：clinical irregular multivariate time series, observation-process modeling, informative missingness, residual adaptation, ICU prediction, backbone-agnostic plug-in

### 场景、任务与核心难点

OPERA 面向临床 irregular multivariate time series classification。输入是 ICU 公共基准中的多变量不规则观测：不同变量在不同时间被测，某些变量密集出现，某些变量长时间缺失，且“测了多少、何时测、测了哪些变量”本身携带预测信息。论文关注的是一个很实际的问题：已有 IMTS backbone 各有自己的编码方式，例如 RNN、Transformer、set/event encoder 或连续时间模型；若每个架构都单独设计 missingness / observation module，很难比较，也难以迁移到已有模型。

核心难点在于，观测过程既有信息也有风险。测量频率、变量选择和观测时间能够改善 ICU 风险预测，但它们往往被和具体模型主干深度耦合，导致可解释性和可插拔性不足。OPERA 的做法是把观测过程提升为 patient-level 的显式分支：Observation-Process Encoder 只使用 observation times 和 variable identities，不使用实际测量值，构造关于 monitoring amount、timing 和 variable selection 的可读描述符；随后 Residual Observation Gate 根据观测过程表征和 backbone 原有患者表征，向原 readout 加一个门控残差修正。这样它不替换原模型，而是在原有 patient representation 上显式补入“这个病人是如何被观察的”。

### 审稿人视角：价值与不足

最有价值的思想是把 observation process 从隐式 mask/delta-t 特征变成独立、可检查、可插拔的建模对象。对审稿人而言，这比再提出一个完整 IMTS backbone 更有诊断价值：同一个 OPERA 接口可以接到五种不同 backbone 上，若都得到提升，就说明观测过程分支捕获到的是相对通用的 monitoring signal，而不是某个架构的偶然技巧。索引页中的 reviewer summary 也指出，OPERA 在三个 ICU cohort、五个 neural backbone 上做配对实验，并用 observation-only gradient boosting 与消融证明“只看监测模式”确实有预测信息。

不足也很关键。首先，它当前只是 ICLR 2027 under-review/索引页状态，不能当作已录用顶会结论。其次，现有证据更强地说明“加入监测摘要有用”，但不一定充分证明 OPERA 的具体 descriptor 和 gated residual 是最优设计；一些 direct concat 或 learnable encoder 对照的容量、选择过程和参数细节仍需要更清楚。更重要的是，论文主要在随机同分布 ICU split 上证明有效，并明确提到跨机构 transfer 尚未测试。也就是说，OPERA 很可能提升同院预测，但仍可能把医院特定测量政策包装成可迁移风险证据。

### 对 Sampling-Policy Shift 的启发

OPERA 对 Sampling-Policy Shift 的横向启发非常直接：采样策略偏移应先被显式量化，而不是只作为 mask/delta-t 被扔进主干模型。monitoring amount、timing、variable selection 这些描述符可以直接变成 policy descriptors，用于回答“模型从患者状态获益，还是从医院如何观察患者获益”。如果 OPERA 的 observation residual 在源院带来提升，却在目标院或反事实采样策略下改变方向，就说明原模型可能依赖了不可迁移的观测政策。

纵向深化上，可以把 OPERA 改造成 state-policy residual adapter。state backbone 只学习跨采样政策稳定的病程表示；observation-process branch 不再直接无约束地修正风险 logit，而是分成 policy calibration residual 与 policy warning residual：前者只用于校准和不确定性，后者用于偏移告警。训练时对同一潜在轨迹生成多种 observation policy，要求 state logits 稳定，同时约束 observation residual 不得主导类别边界。这样能把 OPERA 的“观测过程可插拔增益”推进到“观测过程可审计、可隔离、可校准”的 Sampling-Policy Shift 解决框架。

## 2. Neural Belief-State Filtering with Cross-Variable Coupling for Irregular Time Series

- 方法名：NBSF / Neural Belief-State Filtering
- 会议/状态：ICLR 2027 under-review 索引页；尚未确认录用
- 作者：当前可检索索引页未披露
- 索引页：https://acceptodds.com/papers/iclr2027-40144
- 关键词：irregular time series, clinical time series, probabilistic filtering, continuous-discrete state-space model, cross-variable assimilation, belief-state estimation, uncertainty quantification

### 场景、任务与核心难点

NBSF 面向不规则、多变量、部分可观测的临床时间序列建模。典型 ICU 场景中，一个变量的新观测并不会只改变该变量本身的解释：例如乳酸、血压、氧合或某个化验的突然出现和数值变化，可能立刻改变我们对其他尚未复测变量以及患者潜在状态的信念。传统 RNN/Transformer 往往在观测 token 被编码后，依靠后续隐藏状态传播这种跨变量影响；许多连续时间模型则在不规则时间间隔之间传播 latent state，但对“事件时刻如何同化一条新观测并即时更新其他变量 belief”处理不够显式。

论文的核心难点是：如何在不维护昂贵 dense covariance 的前提下，让不规则事件流具备类似滤波器的 belief update。NBSF 维护 observed 与 latent variables 的概率 belief，在观测间隔中用 structured exponential-decay backbone 和 gap-dependent nonlinear residual 做连续传播；当某个变量被观测到时，再通过 learned innovation-driven update 进行离散同化。关键设计是 cross-variable assimilation：local-coordinate 版本只更新被观测变量，dense-gain 和 nonlinear 版本允许一个变量的 innovation 直接修正其他未观测变量的 belief。索引页显示，作者在四个临床 benchmark 和一个 controlled sensing task 中比较这些变体，发现 event-time cross-variable information flow 在 direct target observations 稀缺或被抑制时尤其有用，dense-gain 变体往往是更一致的简单实现。

### 审稿人视角：价值与不足

最有价值的思想是把 IMTS 的“变量间信息流”放回到滤波语义中讨论。很多 clinical IMTS 模型只在 attention、graph edge 或后端 pooling 中混合变量；NBSF 关心的是更早的事件时刻：某个变量一被测到，是否应立即改变对其他变量和整体病程的概率信念。这个机制很适合临床场景，因为真实医生也会把单项新证据即时融入整体患者状态，而不是等到所有变量都再次被测量。另一个优点是机制级评估较强：索引页 reviews 提到 target suppression、before-first / pre-assimilation prediction、变量置乱和参数匹配对照，这些实验比单纯报告 AUROC 更能说明 cross-variable assimilation 的作用边界。

不足在于，NBSF 当前同样只是 ICLR 2027 under-review/索引页状态；而且审稿意见显示，证据更支持“事件时刻跨变量信息传递”这个原则，而不一定支持完整 nonlinear 架构的每个组件。dense-gain 在多项 belief-quality 或 target-suppression 设置中更稳定，hybrid propagation、latent block 和 nonlinear update 的必要性并不总是成立。更重要的是，NBSF 的 belief update 仍可能同时吸收 patient-state signal 与 observation-policy signal：一个变量被测到本身就可能来自医院流程、告警规则或医生怀疑。若不显式区分这些来源，cross-variable assimilation 可能把“这个变量为何被测”传播成全局病情 belief。

### 对 Sampling-Policy Shift 的启发

NBSF 对 Sampling-Policy Shift 的横向启发是：策略偏移会发生在 belief assimilation 的瞬间，而不仅发生在最终分类头。不同医院中，同一变量的新观测可能代表不同的采样决策：在医院 A，乳酸被测可能是常规筛查；在医院 B，它可能只在高度怀疑休克时被下单。若滤波器把这个 observation event 立即传播到其他变量 belief，那么同样的观测动作在不同政策下会产生不同 hidden-state drift。对策略偏移评估而言，应检查 event-time update gain、pre/post-assimilation belief jump、cross-variable belief revision 和 uncertainty 是否跨采样政策稳定。

纵向深化上，可以设计 policy-aware NBSF。state belief 表示患者潜在生理状态，接受跨策略稳定的数值 innovation；policy belief 表示观测制度、变量可见性、target suppression、联测规则和医院流程。事件同化时，数值 innovation 进入 state update，观测动作本身和变量选择进入 policy update；分类头主要读取 state belief，policy belief 只用于校准、拒识和偏移告警。训练时对同一潜在病程生成多套采样策略，约束 state belief 和 logits 保持一致，同时允许 policy belief 区分策略。这样能把 NBSF 的“跨变量 belief filtering”推进到“区分病程信念更新与采样政策信念更新”的非规则采样分类框架。
