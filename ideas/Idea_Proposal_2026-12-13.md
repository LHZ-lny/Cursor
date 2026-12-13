# Title: Do-GainLicense Assimilation Clamp：面向采样策略偏移的跨变量同化许可证分类器

## 0. 强制读取记录与思维黑名单

### 已读取与检索材料

- 已检索 `my_work_summary.md`、`*summary*.md`、`*Summary*.md`、`*work*.md` 与中文 `*总结*.md`：当前仓库未检出 `my_work_summary.md` 或可替代总结文件，因此本轮以自动化记忆、仓库内全部 `ideas/Idea_Proposal_*.md`、`paper_daily.md` 与近期日期版 `paper_daily_2026-12-08.md`、`paper_daily_2026-12-09.md`、`paper_daily_2026-12-12.md` 作为去重与灵感来源。
- 已读取自动化记忆 `MEMORIES.md`，其中记录了更早 proposal 的核心机制黑名单。
- 已抽取当前仓库历史提案标题、黑名单与核心方法段，覆盖已落盘的 `Do-Hazard Nullifier` 至 `Do-AnswerLock Interrogation Firewall`。
- 已重点读取近期 paper daily 的新增对象：
  - **OPERA**：把 observation process 显式编码为 monitoring amount、timing、variable selection 等可读描述符，并以 residual adapter 接入 backbone；其风险是 observation residual 可能在跨院采样政策改变时反向或过强。
  - **NBSF**：在事件时刻用 innovation-driven update 立即修正其他变量 belief，强调 cross-variable assimilation；其风险是同化增益可能把“为何测这个变量”的政策信号传播到全局病情 belief。
  - **LogSig-SSM**：多尺度 log-signature + SSM 高效压缩不规则路径几何，但本轮不采用 signature / shuffle algebra 作为主表示。
  - **Measurement-Triggered Channel Memories**：通道测量触发 slot 更新非常强，但本轮不采用 state-policy dual channel memory 或 answer-lock 写入权限作为主创新。

### 历史核心机制黑名单

本提案明确避开以下已出现或高度相邻的主创新机制：

1. hazard point process、采样 score 零空间、hazard-driven resampling、do-risk variance。
2. 图流 commutator、posterior quotient、density ratio / doubly robust target measure、policy gauge horizontal transport。
3. protocol tax / additive evidence market、queue debt、MDL episode transducer、counterchoice utility。
4. optional-stopping martingale、randomized smoothing、conformal sleeves、control barrier certificates。
5. topology capsules、sheaf gluing、sequent proof、principal strata、Blackwell experiment / Le Cam deficiency。
6. solver trace front-door、IV / control function、Borda jury、PAC-Bayes witness field。
7. Krylov annihilator、Nyström volume、tropical routes、fixed viva、disease-progress poset clock。
8. IRT-DIF、RG fixed point、privacy cloak、CauKer falsification forge、JEPA debate、PID semantic prism、Noether action。
9. renewal exposure meter、palimpsest memory write budget、SSA dead-code elimination、Robin/Green boundary solver。
10. Lyapunov interval observer、RMT BBP spike/bulk、RIP sparse recovery、factorial cumulants、risk-jump circuit breaker。
11. Boehm knot surgery、anchor-cone freshness demixing、Cauchy residue firewall、microlocal wavefront cone。
12. state-policy dual SSM / dual channel memory / dual modal classifier、typed taint ledger、value-dominant certificate。
13. measurement question-answer lock、delayed-answer jump lock、cross-patient question swap covenant。
14. log-signature 或 policy-word signature 作为核心表示、shuffle algebra counterterm、频域掩码对比学习、mask-only adversarial branch。
15. 直接把 OPERA observation descriptor 作为 residual logit、直接把 NBSF 拆成 state belief / policy belief 双分支。

### 本轮正交性声明

Do-GainLicense 不再问“哪些 token 可以进入分类头”，也不再把事件拆成 Question/Answer、类型账本或双分支记忆。它把采样偏移聚焦在一个更细的瞬间：

> 当某个变量被观测到时，模型是否有资格把这个变量的 innovation 同化到其他未观测变量的 belief 中？

NBSF 告诉我们 cross-variable assimilation 很重要；OPERA 告诉我们 observation process 必须被显式量化。Do-GainLicense 的核心是把二者连接成 **同化增益许可证**：

- 每条 source-variable 到 target-variable 的 belief update 都是候选同化增益；
- 候选增益只有在 held-out target prediction 中证明“这个 source innovation 真能改善目标变量 belief”，才获得 license；
- OPERA 式 observation-process descriptor 只作为反事实压力测试变量，用来检查 license 是否随采样政策漂移，而不直接进入分类主路径；
- 分类器读取的是经过 licensed gain clamp 后的 belief state，而不是 observation descriptor、mask shortcut、问询节律或 policy branch。

---

## 1. Motivation: 为什么这个结合能解决采样偏移问题

近期 paper daily 暴露出一个关键缺口：现有不规则时序模型往往把“事件到达”直接当作可更新全局状态的机会。

- **OPERA** 证明 observation process 本身能被显式编码，并且对预测有用；但如果它以 residual adapter 直接修正 logit，就可能把医院流程、测量密度、变量选择习惯包装成风险证据。
- **NBSF** 证明一个变量的新观测应即时改变其他变量 belief；但若 `lactate` 在医院 A 是常规筛查、在医院 B 只在疑似休克时被测，同一条 `lactate` observation event 的跨变量 gain 就可能含有不同政策含义。

采样策略偏移最危险的不是单个 mask feature 被分类器读取，而是 **policy-triggered assimilation cascade**：

```text
某变量被测 -> innovation 被放大 -> 多个未观测变量 belief 同时漂移 -> 分类 logit 改变
```

如果这个 cascade 的 gain 来自真实生理耦合，它应该跨采样政策稳定；如果来自医院测量流程，它会随着 OPERA-style monitoring descriptor 改变而漂移。Do-GainLicense 因此不禁止 cross-variable update，而是要求每条 update 通过两个条件：

1. **Held-out utility**：同化后确实提升被压制目标变量的值预测或 uncertainty calibration。
2. **Policy non-reactivity**：在同一潜在病程的反事实采样策略下，license 不随 monitoring amount、timing、variable selection 的变化而改变。

这能把当前“采样解耦/反事实干预”框架从“view-level logit consistency”推进到“event-time assimilation permission”：同一个数值新息可以更新哪些变量，不由采样制度决定，而由可验证的跨变量预测收益决定。

---

## 2. Methodology: 具体修改点

### 2.1 改 Dataloader：Gain-License Challenge Bank

原始不规则事件：

```text
e_i = (t_i, variable_i, value_i, mask_i, quality_i)
```

collator 为每个 batch 构造三类训练挑战：

1. **Target-suppression challenge**
   - 随机选择一部分变量在若干窗口内作为 `target variables`，把它们的真实观测从 encoder 输入中隐藏；
   - 保留这些真实值作为 held-out target，用于评估某个 source innovation 是否能改善目标变量 belief。

2. **Observation descriptor stress**
   - 基于 OPERA 思想计算 patient-level 与 local-window descriptors：
     - monitoring amount；
     - event timing histogram；
     - variable selection entropy；
     - co-measurement rate；
     - last-seen age profile。
   - 这些 descriptor 不输入 classifier，只用于 loss 中惩罚 license 对采样政策的反应性。

3. **Counterfactual schedule replicas**
   - 对同一条潜在病程构造 routine thinning、alarm burst、panel pack/split、low-duty stretch 等反事实 schedule；
   - 保持可用 value multiset 或局部 value innovation 尽量一致；
   - 要求同一 source-to-target assimilation license 在 replicas 中保持稳定。

返回 batch：

```python
{
    "times": Tensor[B, T],
    "variables": Tensor[B, T],
    "values": Tensor[B, T],
    "observed": Tensor[B, T],
    "valid": Tensor[B, T],
    "labels": Tensor[B],
    "target_mask": Tensor[B, T],          # held-out values for licensing
    "heldout_values": Tensor[B, T],
    "obs_descriptors": Tensor[B, P],      # OPERA-style descriptors
    "cf_views": List[Dict[str, Tensor]],  # counterfactual schedules
}
```

### 2.2 改 Encoder：Licensed Cross-Variable Assimilation Layer

基础 belief state 为每个变量维护均值、方差与隐藏状态：

```text
b_j(t) = (mu_j(t), logvar_j(t), h_j(t))
```

当事件 `(v=s, x_s, t)` 到达时，先计算 source innovation：

```text
r_s = (x_s - mu_s^- ) / sigma_s^-
u_s = InnovationEncoder(variable=s, value=x_s, residual=r_s, delta_t)
```

然后生成从 source variable `s` 到所有 target variable `j` 的候选 update：

```text
g_{s->j} = GainNet(h_s^-, h_j^-, u_s, delta_t)
candidate_delta_j = g_{s->j} * DeltaNet(u_s, h_j^-)
```

关键新增模块是 license head：

```text
license_{s->j} = sigmoid(LicenseNet(u_s, h_j^-, uncertainty_j^-))
```

最终 belief update 被 clamp：

```text
h_j^+ = h_j^- + license_{s->j} * candidate_delta_j
mu_j^+, logvar_j^+ = BeliefHead(h_j^+)
```

分类只读取最后的 licensed belief pooling：

```text
z = Pool({h_j(T), mu_j(T), logvar_j(T)}_{j=1}^D)
logits = Classifier(z)
```

注意：

- observation descriptor 不参与 `Classifier(z)`；
- license 不是 policy branch、type ledger、question-answer gate，也不是 mask-only adversary；
- license 的监督来自 held-out target prediction improvement，而不是标签或环境 id。

### 2.3 改 Loss：Assimilation Permission Discipline

总损失：

```text
L = L_cls
  + alpha * L_heldout_gain_utility
  + beta  * L_license_policy_nonreactivity
  + gamma * L_unlicensed_quarantine
  + eta   * L_uncertainty_honesty
  + rho   * L_counterfactual_license_clamp
```

#### A. 分类损失 `L_cls`

只使用 licensed belief state：

```text
L_cls = CE(logits, y)
```

#### B. Held-out Gain Utility `L_heldout_gain_utility`

对被 suppression 的 target observation，比较同化前后目标变量的 NLL：

```text
advantage_{s->j} =
    NLL(x_j^heldout; mu_j^before, sigma_j^before)
  - NLL(x_j^heldout; mu_j^after,  sigma_j^after)
```

如果某条 source-to-target update 真能降低 held-out NLL，它才应获得更高 license：

```text
license_target = stopgrad(sigmoid(advantage / temperature))
L_heldout_gain_utility = BCE(license_{s->j}, license_target)
```

这让 cross-variable gain 的权限来自“预测其他变量是否真的更准”，而不是来自 source variable 是否常被某类患者测量。

#### C. License Policy Non-Reactivity `L_license_policy_nonreactivity`

用 OPERA-style observation descriptors 做压力测试。对同一底层样本的 factual 与 counterfactual schedule replicas，惩罚 license 对 descriptor 差异的敏感性：

```text
L_license_policy_nonreactivity =
    || license_fact - license_cf ||_1
      / (|| value_innovation_fact - value_innovation_cf ||_1 + eps)
```

并加入 descriptor-gradient penalty：

```text
L_desc_grad = || d mean(license) / d obs_descriptors ||_2^2
```

descriptor 可以被模型用来报告偏移强度，但不能决定某条生理同化边是否被许可。

#### D. Unlicensed Quarantine `L_unlicensed_quarantine`

如果 license 低，候选 update 不应通过残差路径偷偷改变 belief：

```text
L_unlicensed_quarantine =
    mean((1 - license_{s->j}) * ||candidate_delta_j||_2)
```

这不是把 policy signal 对抗掉，而是约束“未通过 held-out utility 的跨变量更新”保持小幅。

#### E. Uncertainty Honesty `L_uncertainty_honesty`

当 target 长时间未被直接观测，且没有 licensed source update 支持时，模型不能过度自信：

```text
L_uncertainty_honesty =
    ReLU(min_logvar - logvar_j) * (1 - max_source_license_to_j)
```

这避免低频采样下模型凭测量制度伪造稳定 belief。

#### F. Counterfactual License Clamp `L_counterfactual_license_clamp`

对 routine thinning、alarm burst、panel pack/split、low-duty stretch 等 schedule replicas：

```text
L_counterfactual_license_clamp =
    || LicenseMatrix_fact - LicenseMatrix_cf ||_F
  + || logits_fact - logits_cf ||_2^2 * stopgrad(mean_license_stability)
```

不同于普通 logit consistency：只有当 license matrix 已经稳定时才收紧 logits；若采样策略导致 held-out utility 不足，模型应表现为 uncertainty 上升，而不是强行保持 confident logit。

### 2.4 与当前“采样解耦/反事实干预”框架的结合方式

可以直接替换当前框架中的三个部件：

1. **Dataloader**
   - 现有 counterfactual sampler 继续生成多套采样策略；
   - 新增 target-suppression challenge 与 OPERA-style descriptors；
   - 每个反事实 view 不再只服务于 representation consistency，而是服务于 license stability audit。

2. **Encoder**
   - 原 backbone 可保留为 per-variable belief stem；
   - 在事件同化处插入 `LicensedAssimilationLayer`；
   - 分类头读取 licensed belief pooling。

3. **Loss**
   - 用 held-out gain utility 替代简单 policy adversarial / IRM；
   - 用 license non-reactivity 替代 descriptor residual adapter；
   - 用 uncertainty honesty 处理低采样率不可恢复区域。

---

## 3. Code Draft: PyTorch 核心模块草稿

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GainLicenseOutput:
    logits: torch.Tensor
    belief_hidden: torch.Tensor
    belief_mu: torch.Tensor
    belief_logvar: torch.Tensor
    license_trace: torch.Tensor
    candidate_delta_trace: torch.Tensor
    innovation_trace: torch.Tensor


class LicensedAssimilationLayer(nn.Module):
    """Event-time cross-variable update with held-out-utility licenses."""

    def __init__(self, num_variables: int, hidden_dim: int):
        super().__init__()
        self.num_variables = num_variables
        self.hidden_dim = hidden_dim

        self.var_emb = nn.Embedding(num_variables, hidden_dim)
        self.innovation_net = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gain_net = nn.Sequential(
            nn.Linear(hidden_dim * 3 + 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.delta_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.license_net = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.belief_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward_event(
        self,
        h: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        variable: torch.Tensor,
        value: torch.Tensor,
        delta_t: torch.Tensor,
        observed: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assimilate one event.

        Args:
            h: [B, D, H] per-variable hidden belief.
            mu/logvar: [B, D] predictive belief before observing current event.
            variable: [B] source variable id.
            value: [B] observed value for the source variable.
            delta_t: [B] elapsed time since previous event.
            observed: [B] whether this event is real, not padding.
        """
        bsz, num_variables, hidden_dim = h.shape
        batch_idx = torch.arange(bsz, device=h.device)
        src_h = h[batch_idx, variable]  # [B, H]
        src_mu = mu[batch_idx, variable]
        src_logvar = logvar[batch_idx, variable].clamp(-8.0, 6.0)
        src_std = torch.exp(0.5 * src_logvar).clamp_min(1e-4)
        residual = (value - src_mu) / src_std

        src_token = torch.cat(
            [
                self.var_emb(variable),
                value.unsqueeze(-1),
                residual.unsqueeze(-1),
                delta_t.unsqueeze(-1),
                torch.log1p(delta_t.clamp_min(0.0)).unsqueeze(-1),
            ],
            dim=-1,
        )
        innovation = self.innovation_net(src_token)  # [B, H]

        src_rep = innovation.unsqueeze(1).expand(-1, num_variables, -1)
        var_uncertainty = logvar.unsqueeze(-1)
        dt_feat = torch.stack(
            [delta_t, torch.log1p(delta_t.clamp_min(0.0))],
            dim=-1,
        ).unsqueeze(1).expand(-1, num_variables, -1)

        gain_input = torch.cat([src_rep, src_h.unsqueeze(1).expand_as(h), h, dt_feat], dim=-1)
        raw_gain = self.gain_net(gain_input).squeeze(-1)  # [B, D]
        gain = torch.tanh(raw_gain)

        delta_input = torch.cat([src_rep, h], dim=-1)
        candidate_delta = gain.unsqueeze(-1) * self.delta_net(delta_input)  # [B, D, H]

        license_input = torch.cat(
            [
                src_rep,
                h,
                var_uncertainty,
                residual.abs().unsqueeze(-1).unsqueeze(1).expand(-1, num_variables, -1),
                observed.float().unsqueeze(-1).unsqueeze(1).expand(-1, num_variables, -1),
            ],
            dim=-1,
        )
        license_score = self.license_net(license_input).squeeze(-1)
        license_prob = torch.sigmoid(license_score) * observed.float().unsqueeze(-1)

        h_next = h + license_prob.unsqueeze(-1) * candidate_delta

        # Directly observed source variable is always allowed to refresh its own belief.
        source_refresh = innovation.unsqueeze(1)
        source_mask = F.one_hot(variable, num_classes=num_variables).bool().unsqueeze(-1)
        h_next = torch.where(source_mask, 0.5 * h_next + 0.5 * source_refresh, h_next)

        belief_params = self.belief_head(h_next).squeeze(-1)
        mu_next = belief_params[..., 0]
        logvar_next = belief_params[..., 1].clamp(-8.0, 6.0)

        valid_mask = observed.bool().view(bsz, 1, 1)
        h_next = torch.where(valid_mask, h_next, h)
        mu_next = torch.where(observed.bool().view(bsz, 1), mu_next, mu)
        logvar_next = torch.where(observed.bool().view(bsz, 1), logvar_next, logvar)

        return h_next, mu_next, logvar_next, license_prob, candidate_delta, residual


class DoGainLicenseClassifier(nn.Module):
    def __init__(self, num_variables: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.num_variables = num_variables
        self.hidden_dim = hidden_dim
        self.init_hidden = nn.Parameter(torch.zeros(num_variables, hidden_dim))
        self.init_mu = nn.Parameter(torch.zeros(num_variables))
        self.init_logvar = nn.Parameter(torch.zeros(num_variables))
        self.assim = LicensedAssimilationLayer(num_variables, hidden_dim)
        self.readout = nn.Sequential(
            nn.LayerNorm(num_variables * (hidden_dim + 2)),
            nn.Linear(num_variables * (hidden_dim + 2), hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        times: torch.Tensor,
        variables: torch.Tensor,
        values: torch.Tensor,
        observed: torch.Tensor,
        valid: torch.Tensor,
    ) -> GainLicenseOutput:
        bsz, steps = times.shape
        h = self.init_hidden.unsqueeze(0).expand(bsz, -1, -1)
        mu = self.init_mu.unsqueeze(0).expand(bsz, -1)
        logvar = self.init_logvar.unsqueeze(0).expand(bsz, -1)

        delta_t = torch.zeros_like(times)
        delta_t[:, 1:] = (times[:, 1:] - times[:, :-1]).clamp_min(0.0)

        licenses: List[torch.Tensor] = []
        deltas: List[torch.Tensor] = []
        residuals: List[torch.Tensor] = []
        event_valid = observed.float() * valid.float()

        for step in range(steps):
            h, mu, logvar, lic, cand_delta, residual = self.assim.forward_event(
                h=h,
                mu=mu,
                logvar=logvar,
                variable=variables[:, step],
                value=values[:, step],
                delta_t=delta_t[:, step],
                observed=event_valid[:, step],
            )
            licenses.append(lic)
            deltas.append(cand_delta)
            residuals.append(residual)

        pooled = torch.cat([h, mu.unsqueeze(-1), logvar.unsqueeze(-1)], dim=-1)
        logits = self.readout(pooled.flatten(start_dim=1))
        return GainLicenseOutput(
            logits=logits,
            belief_hidden=h,
            belief_mu=mu,
            belief_logvar=logvar,
            license_trace=torch.stack(licenses, dim=1),
            candidate_delta_trace=torch.stack(deltas, dim=1),
            innovation_trace=torch.stack(residuals, dim=1),
        )


def gaussian_nll(value: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    logvar = logvar.clamp(-8.0, 6.0)
    return 0.5 * (logvar + (value - mu).pow(2) / torch.exp(logvar).clamp_min(1e-6))


def gain_license_losses(
    factual: GainLicenseOutput,
    counterfactual: Optional[GainLicenseOutput],
    labels: torch.Tensor,
    heldout_values: torch.Tensor,
    heldout_mask: torch.Tensor,
    before_mu: torch.Tensor,
    before_logvar: torch.Tensor,
    obs_descriptors: Optional[torch.Tensor] = None,
    alpha: float = 1.0,
    beta: float = 0.5,
    gamma: float = 0.1,
    eta: float = 0.05,
) -> Dict[str, torch.Tensor]:
    cls = F.cross_entropy(factual.logits, labels)

    after_nll = gaussian_nll(heldout_values, factual.belief_mu, factual.belief_logvar)
    before_nll = gaussian_nll(heldout_values, before_mu, before_logvar)
    advantage = (before_nll - after_nll).detach()
    license_target = torch.sigmoid(advantage)

    # Aggregate source-event licenses into target-variable permission scores.
    target_license = factual.license_trace.max(dim=1).values
    utility = F.binary_cross_entropy(
        target_license.clamp(1e-5, 1.0 - 1e-5),
        license_target,
        reduction="none",
    )
    utility = (utility * heldout_mask.float()).sum() / heldout_mask.float().sum().clamp_min(1.0)

    unlicensed_delta = (
        (1.0 - factual.license_trace).unsqueeze(-1)
        * factual.candidate_delta_trace.norm(dim=-1, keepdim=True)
    ).mean()

    max_license = target_license.detach()
    uncertainty_floor = -2.0
    uncertainty_honesty = (
        F.relu(uncertainty_floor - factual.belief_logvar)
        * (1.0 - max_license)
        * heldout_mask.float()
    ).sum() / heldout_mask.float().sum().clamp_min(1.0)

    if counterfactual is None:
        license_clamp = factual.logits.new_tensor(0.0)
    else:
        license_clamp = F.l1_loss(factual.license_trace, counterfactual.license_trace)
        stable = torch.exp(-license_clamp.detach())
        license_clamp = license_clamp + stable * F.mse_loss(factual.logits, counterfactual.logits)

    # If descriptors require gradients in a training wrapper, this term penalizes direct license dependence.
    if obs_descriptors is not None and obs_descriptors.requires_grad:
        mean_license = factual.license_trace.mean()
        grad = torch.autograd.grad(
            mean_license,
            obs_descriptors,
            retain_graph=True,
            create_graph=True,
            allow_unused=True,
        )[0]
        desc_grad = factual.logits.new_tensor(0.0) if grad is None else grad.pow(2).mean()
    else:
        desc_grad = factual.logits.new_tensor(0.0)

    total = (
        cls
        + alpha * utility
        + beta * license_clamp
        + gamma * unlicensed_delta
        + eta * uncertainty_honesty
        + beta * desc_grad
    )
    return {
        "loss": total,
        "cls": cls.detach(),
        "heldout_gain_utility": utility.detach(),
        "license_clamp": license_clamp.detach(),
        "unlicensed_quarantine": unlicensed_delta.detach(),
        "uncertainty_honesty": uncertainty_honesty.detach(),
        "descriptor_grad": desc_grad.detach(),
    }
```

---

## 4. 实验切入点

1. **跨采样策略反事实评估**
   - 在 P19 / P12 / MIMIC-IV / eICU 上构造 routine thinning、alarm burst、panel split、low-duty stretch；
   - 报告 AUROC/AUPRC、ECE、counterfactual logit drift、license matrix drift。

2. **Target suppression 机制评估**
   - 隐藏 lactate、WBC、creatinine、BP 等变量的部分窗口；
   - 比较 licensed gain 是否能提升 held-out NLL；
   - 检查 gain 是否集中在临床合理 source-target 对上。

3. **Policy descriptor stress**
   - 用 OPERA-style descriptors 预测环境或医院；
   - 证明 descriptors 可以高效识别 policy shift，但主模型 license 与 logit 不依赖 descriptor 变化。

4. **与 NBSF / OPERA 的关键对照**
   - NBSF dense-gain：强 assimilation，但可能随 policy 漂移；
   - OPERA residual adapter：强 monitoring signal，但可能直接修正风险；
   - Do-GainLicense：保留 assimilation 能力，但每条 cross-variable update 要通过 held-out utility 与 counterfactual schedule audit。

5. **消融**
   - 去掉 held-out gain utility；
   - 去掉 descriptor non-reactivity；
   - 去掉 unlicensed quarantine；
   - 把 license 替换为普通 attention gate；
   - 把 OPERA descriptor 直接 concat 到 readout。

---

## 5. 预期创新性

- **机制层面正交**：不同于类型账本、问答锁、双分支 state-policy、conformal、martingale、topology、signature、modal energy、RIP/RMT 等历史路线，本方案把核心创新放在 event-time cross-variable assimilation gain 的可许可性。
- **与近期 paper 连接紧密**：继承 NBSF 的 cross-variable belief update，但为每条 gain 增加可证伪的 held-out utility；吸收 OPERA 的 observation-process descriptor，但把 descriptor 降级为压力测试和审计变量，而不是分类残差。
- **因果干预粒度更细**：反事实采样不只测试最终 logit，而是测试 “某个 source innovation 是否仍有资格更新某个 target belief”。
- **审稿卖点清晰**：Sampling-policy shift 下，模型失败往往不是因为没有捕捉变量关系，而是捕捉了错误来源的变量关系；Do-GainLicense 给变量关系一个可训练、可审计、可反事实验证的许可证制度。

---

## 6. 一句话投稿卖点

Do-GainLicense 把非规则采样分类中的跨变量 belief update 变成“持证同化”：只有能在 held-out target 上证明预测收益、且不随 observation-process descriptor 漂移的 source-to-target gain，才允许影响最终风险分类。
