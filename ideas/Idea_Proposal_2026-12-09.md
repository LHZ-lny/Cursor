# Title: Do-TaintLedger Typed Transport：面向采样策略偏移的因果污点类型账本分类器

## 0. 强制读取记录与思维黑名单

### 已读取与检索材料

- 已搜索 `my_work_summary.md`、`*summary*.md`、`*work*.md` 与 `*总结*.md`：当前仓库未检出该文件；因此本轮以自动化记忆、`ideas/Idea_Proposal_*.md`、`paper_daily.md` 与日期版 `paper_daily_*.md` 的历史摘要作为去重来源。
- 已读取自动化记忆 `MEMORIES.md` 及近期历史提案记忆：`idea_2026-09-27.md`、`idea_2026-09-28.md`、`idea_2026-09-29.md`、`idea_2026-09-30.md`、`idea_2026-10-14.md`、`idea_2026-10-15.md`。
- 已抽取当前仓库 `ideas/Idea_Proposal_*.md` 的标题、黑名单、核心方法段与卖点，覆盖已落盘提案。
- 已读取 `paper_daily.md` 最新段落，重点纳入 2026-12-08 更新中的：
  - **MASCIT**：mask-aware state-space classifier 暴露出 mask geometry / valid-step / padding 本身可成为强分类信号。
  - **ALPHABET**：interval-aware recurrence 用稳定指数传输把 elapsed time 纳入状态更新，并提供可审计的历史聚合接口。

### 历史核心机制黑名单

本提案明确避开以下已出现主机制，不把它们作为创新核心：

1. hazard point process、采样 score 零空间、hazard-driven resampling、do-risk variance。
2. 图流 commutator surgery、gauge horizontal transport、后验 quotient、Radon-Nikodym / doubly robust target measure。
3. additive evidence market、queue debt、MDL episode transducer、counterchoice utility。
4. martingale optional stopping、randomized smoothing、conformal sleeves、control barrier certificates。
5. topology capsules、sheaf gluing、sequent proof、principal strata、Blackwell experiment / Le Cam deficiency。
6. PAC-Bayes witness posterior、time-weighted receptive-field witness、ChronoFlow-generated witness environments。
7. Cauchy residue / meromorphic contour、microlocal wavefront cone、Boehm knot surgery、anchor-cone freshness demixing。
8. Lyapunov interval observer、Robin boundary field、RIP sparse recovery、palimpsest memory write budget。
9. state-policy dual SSM / dual modal classifier、modal energy readout、mask-only adversarial branch 作为主路径。

### 本轮正交性声明

Do-TaintLedger 不再把目标设为“学一个不变表示”或“把 state/policy 分成两条 encoder”。它把采样偏移看作 **计算图中的信息流类型污染**：每个 token、每次 interval transport、每次 attention/message passing 都必须维护一个可微类型账本，记录分类证据究竟来自 value semantics、elapsed-time transport、mask/valid-step geometry，还是 co-observation / padding / policy edit。分类头只允许消费被账本认证为 value-dominant 的 state certificate；如果 policy-only 反事实编辑能改变 logit，类型检查器必须给出可追责的 taint violation。

## 1. Motivation: 为什么这个结合能解决采样偏移问题

MASCIT 的启发是一个警告：在 naturally irregular time series 中，mask geometry、valid-step、padding 长度和变量可见性本身就足以支撑强分类器。这说明采样策略偏移不只是输入缺失带来的信息不足，而是 **模型计算图允许 mask 信息直接流向类别 logit**。

ALPHABET 的启发是另一个接口：elapsed time 可以通过稳定的 interval-aware transport 进入状态更新，而不必被粗暴离散化或插补。但 elapsed time 也有双重语义：它既可能是生理状态持续时间，也可能是医院没有复测、设备低 duty-cycle、或者告警后密集采样的结果。

现有“采样解耦/反事实干预”框架通常会生成多种 policy views，然后要求表示或 logits 稳定。问题在于，logit 稳定并不能告诉我们模型内部哪条路径仍在偷用 policy signal；而简单双分支 state/policy encoder 又容易退化为分支命名，缺少逐层责任追踪。

Do-TaintLedger 的关键变化是：把每个计算模块都变成一个 **typed transport operator**。模型不仅输出分类，还输出一份随前向传播同步更新的 taint ledger：

- `V`：value-supported pathology evidence，来自数值变化、阈值穿越、趋势翻转等语义证据。
- `H`：interval transport evidence，来自 elapsed time 对状态衰减/持续的影响。
- `M`：mask/valid-step evidence，来自变量是否被测、padding、有效长度、缺测块。
- `C`：co-observation evidence，来自 panel 联测、同步观测、变量组合出现。
- `P`：policy-edit evidence，来自反事实采样编辑本身，如 routine snap、alarm burst、panel split、low-duty thinning。

分类器最终读取的不再是普通 hidden state，而是通过类型账本认证的 `V-dominant certificate`。这让鲁棒性从“结果上看起来稳定”变成“信息流路径上可审计地不被采样类型污染”。

## 2. Methodology: 具体修改点

### 2.1 改 Encoder：Typed Interval Transport Encoder

输入不规则事件：

```text
e_i = (t_i, variable_i, value_i, mask_i, quality_i)
```

每个事件先被拆成 value stem 与 policy-shape stem，但二者不形成两个独立 encoder，而是形成同一个 token 的类型账本：

```text
h_i = EventStem(value_i, variable_i, delta_t_i, mask_i, quality_i)
tau_i = softmax(TypeHead(h_i)) in R^5   # [V, H, M, C, P]
```

随后用 interval-aware typed transport 更新状态：

```text
z_i = A(delta_t_i, tau_i) z_{i-1} + B(tau_i) h_i
ledger_i = TransportTypeAlgebra(ledger_{i-1}, tau_i, delta_t_i)
```

其中 `A(delta_t_i, tau_i)` 借鉴 ALPHABET 的稳定指数传输，但不读取 modal energies；它只作为可审计的时间传输算子：

```text
A_i = exp(-softplus(lambda) * clamp(delta_t_i, 0, h_max))
```

关键是类型也随状态传播：

- value token 只能提升 `V` 账本；
- elapsed-time transport 会提升 `H`；
- mask / padding / valid-step 会提升 `M`；
- panel 同步会提升 `C`；
- 反事实 edit id 会提升 `P`。

如果一个 hidden coordinate 长期由 `M/C/P` 主导，即使它有高分类相关性，也不能直接进入最终分类证书。

### 2.2 改 Readout：Value-Dominant Certificate，而不是普通 pooling

对每个时间步产生 purity gate：

```text
purity_i = sigmoid(w_v * tau_i[V] - w_m * tau_i[M] - w_c * tau_i[C] - w_p * tau_i[P])
```

最终证书为：

```text
c = sum_i purity_i * z_i / (sum_i purity_i + eps)
logits = Classifier(c)
```

这与历史的 memory slot、evidence market、witness posterior 或 dual-branch readout 不同：readout 的核心不是选择证据单元、竞价、投票或分支隔离，而是 **逐计算路径的类型可用性检查**。

### 2.3 改 Loss：Differentiable Information-Flow Type Checking

总损失：

```text
L = L_cls
  + alpha * L_type_judgment
  + beta  * L_counterfactual_type_preservation
  + gamma * L_taint_leakage
  + eta   * L_value_release
  + rho   * L_policy_unit_test
```

#### A. 分类损失 `L_cls`

只使用 value-dominant certificate 分类：

```text
L_cls = CE(logits_fact, y)
```

#### B. 类型判断损失 `L_type_judgment`

dataloader 为可解释 policy primitives 生成弱类型标签：

- value threshold crossing / slope reversal / clinically meaningful delta -> `V`
- elapsed time dilation without new value -> `H`
- mask insertion / deletion / valid-step padding -> `M`
- panel pack / panel split / co-measurement -> `C`
- explicit counterfactual policy edit id -> `P`

用多标签 BCE 监督类型头：

```text
L_type_judgment = BCE(type_logits, type_targets)
```

#### C. 反事实类型保持 `L_counterfactual_type_preservation`

对同一潜在病程生成 policy-only edits。不是直接要求 logits 一致，而是要求 **最终证书的类型组成** 稳定：

```text
L_counterfactual_type_preservation =
  KL(ledger_cert_fact || ledger_cert_cf) +
  || purity_weighted_value_summary_fact - purity_weighted_value_summary_cf ||_1
```

如果反事实 edit 没有引入 value novelty，那么 `V` 证书不能突然增加；如果确实引入了低频不可恢复导致的语义缺口，模型允许 confidence 降低，但必须在账本中表现为 `H/M` 不确定性，而不是伪造 `V`。

#### D. Taint Leakage `L_taint_leakage`

训练一个冻结分类头副本读取高 taint certificate。如果 high-taint certificate 能预测标签，说明数据中存在 policy shortcut；主模型不被要求消灭它，而是要证明主 logits 与 high-taint certificate 解耦：

```text
L_taint_leakage =
  max(0, margin + cos(c_value, c_taint)) +
  HSIC(logits_main, c_taint)
```

这里 HSIC 只用于审计主 logit 与 taint certificate 的依赖，不复用历史“HSIC redaction checksum”作为主创新。

#### E. Value Release `L_value_release`

为了避免类型系统过度保守、把真实 informative sampling 全部压掉，当事件出现 value novelty 时，必须允许 `V` 类型释放：

```text
L_value_release =
  BCE(tau[V], novelty_target) +
  max(0, tau[M] + tau[C] + tau[P] - tau[V] - release_margin)
```

novelty target 由值域变化、变量内 robust z-score、阈值穿越、趋势方向改变构成，而不是由采样密度构成。

#### F. Policy Unit Test `L_policy_unit_test`

针对 MASCIT 暴露的 mask/valid-step 风险，dataloader 额外构造 mask-only unit tests：

- 只改 padding 和 valid length。
- 只改变量可见性但保持数值 multiset。
- 只改 panel co-observation group。
- 只改 elapsed-time bucket，不改值顺序。

要求这些 unit tests 被账本标记为 `M/C/H/P`，且不能提升 final `V` certificate：

```text
L_policy_unit_test = relu(V_cert_cf - V_cert_fact - value_budget).mean()
```

### 2.4 改 Dataloader：Taint Unit-Test Collator

新增 `TaintLedgerCollator`，每个 batch 返回：

```python
{
    "values": Tensor[B, T, D],
    "times": Tensor[B, T],
    "variables": Tensor[B, T],
    "mask": Tensor[B, T, D],
    "valid": Tensor[B, T],
    "labels": Tensor[B],
    "type_targets": Tensor[B, T, 5],
    "policy_views": List[Dict[str, Tensor]],
    "edit_ids": Tensor[B, R, T],
    "novelty_targets": Tensor[B, T],
}
```

与当前“采样解耦/反事实干预”框架的结合方式：

- 现有 counterfactual sampler 不再只输出 augmented views，而是输出 edit trace。
- 每个 edit trace 都被编译成 `type_targets` 与 `edit_ids`。
- 原 encoder 替换为 `TypedIntervalTransportEncoder`。
- 原 consistency / adversarial loss 替换为 information-flow type checking。

### 2.5 推理阶段

部署时模型输出：

```text
prediction, confidence, taint_report
```

`taint_report` 包含：

- final certificate 中 `V/H/M/C/P` 占比；
- 哪些变量/时间段贡献了高 `M/C/P` taint；
- mask-only / co-observation-only 的 leakage warning；
- 低 `V` 高 `H/M` 样本的拒识或校准建议。

## 3. Code Draft: PyTorch 核心模块草稿

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


TYPE_V = 0  # value-supported pathology semantics
TYPE_H = 1  # elapsed-time / interval transport
TYPE_M = 2  # mask, valid-step, padding geometry
TYPE_C = 3  # co-observation / panel structure
TYPE_P = 4  # explicit policy edit trace


@dataclass
class TaintLedgerOutput:
    logits: torch.Tensor
    certificate: torch.Tensor
    taint_certificate: torch.Tensor
    type_probs: torch.Tensor
    ledger: torch.Tensor
    purity: torch.Tensor


class EventStem(nn.Module):
    def __init__(self, value_dim: int, n_variables: int, hidden_dim: int):
        super().__init__()
        self.var_emb = nn.Embedding(n_variables, hidden_dim)
        self.value_proj = nn.Linear(value_dim, hidden_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.mask_proj = nn.Linear(value_dim, hidden_dim)
        self.mix = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        values: torch.Tensor,
        variables: torch.Tensor,
        delta_t: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # variables: [B, T], values/mask: [B, T, D], delta_t: [B, T]
        log_dt = torch.log1p(delta_t.clamp_min(0.0))
        time_feat = torch.stack(
            [delta_t, log_dt, (delta_t == 0).float()],
            dim=-1,
        )
        h = torch.cat(
            [
                self.value_proj(values),
                self.var_emb(variables),
                self.time_proj(time_feat),
                self.mask_proj(mask.float()),
            ],
            dim=-1,
        )
        return self.mix(h)


class StableTypedTransport(nn.Module):
    """Interval-aware recurrence with a parallel differentiable type ledger."""

    def __init__(self, hidden_dim: int, n_types: int = 5):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_types = n_types
        self.log_decay = nn.Parameter(torch.zeros(hidden_dim))
        self.in_proj = nn.Linear(hidden_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim + n_types, hidden_dim)
        self.type_transition = nn.Sequential(
            nn.Linear(n_types * 2 + 2, 64),
            nn.SiLU(),
            nn.Linear(64, n_types),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        type_probs: torch.Tensor,
        delta_t: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, steps, _ = tokens.shape
        z = tokens.new_zeros(bsz, self.hidden_dim)
        ledger = tokens.new_zeros(bsz, self.n_types)
        states: List[torch.Tensor] = []
        ledgers: List[torch.Tensor] = []

        decay_rate = F.softplus(self.log_decay).view(1, -1)
        for i in range(steps):
            dt_i = delta_t[:, i].clamp_min(0.0).unsqueeze(-1)
            valid_i = valid[:, i].float().unsqueeze(-1)
            tau_i = type_probs[:, i]

            transport = torch.exp(-decay_rate * dt_i.clamp_max(48.0))
            candidate = torch.tanh(self.in_proj(tokens[:, i]))
            update_gate = torch.sigmoid(self.gate(torch.cat([tokens[:, i], tau_i], dim=-1)))
            z_next = transport * z + update_gate * candidate
            z = torch.where(valid_i.bool(), z_next, z)

            ledger_input = torch.cat(
                [
                    ledger,
                    tau_i,
                    torch.log1p(dt_i),
                    valid_i,
                ],
                dim=-1,
            )
            ledger_delta = F.softmax(self.type_transition(ledger_input), dim=-1)
            ledger_next = 0.95 * ledger + 0.05 * ledger_delta + tau_i
            ledger_next = ledger_next / ledger_next.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            ledger = torch.where(valid_i.bool(), ledger_next, ledger)

            states.append(z)
            ledgers.append(ledger)

        return torch.stack(states, dim=1), torch.stack(ledgers, dim=1)


class TypedIntervalTransportEncoder(nn.Module):
    def __init__(
        self,
        value_dim: int,
        n_variables: int,
        hidden_dim: int,
        n_classes: int,
        n_types: int = 5,
    ):
        super().__init__()
        self.stem = EventStem(value_dim, n_variables, hidden_dim)
        self.type_head = nn.Linear(hidden_dim, n_types)
        self.transport = StableTypedTransport(hidden_dim, n_types)
        self.purity_head = nn.Sequential(
            nn.Linear(hidden_dim + n_types, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(
        self,
        values: torch.Tensor,
        times: torch.Tensor,
        variables: torch.Tensor,
        mask: torch.Tensor,
        valid: torch.Tensor,
    ) -> TaintLedgerOutput:
        delta_t = torch.zeros_like(times)
        delta_t[:, 1:] = (times[:, 1:] - times[:, :-1]).clamp_min(0.0)

        tokens = self.stem(values, variables, delta_t, mask)
        type_logits = self.type_head(tokens)
        type_probs = F.softmax(type_logits, dim=-1)

        states, ledger = self.transport(tokens, type_probs, delta_t, valid)

        purity_input = torch.cat([states, ledger], dim=-1)
        learned_purity = torch.sigmoid(self.purity_head(purity_input)).squeeze(-1)
        typed_purity = (
            ledger[..., TYPE_V]
            - ledger[..., TYPE_M]
            - ledger[..., TYPE_C]
            - ledger[..., TYPE_P]
        ).sigmoid()
        purity = learned_purity * typed_purity * valid.float()

        denom = purity.sum(dim=1, keepdim=True).clamp_min(1e-6)
        certificate = (states * purity.unsqueeze(-1)).sum(dim=1) / denom

        taint_score = (
            ledger[..., TYPE_M] + ledger[..., TYPE_C] + ledger[..., TYPE_P]
        ) * valid.float()
        taint_denom = taint_score.sum(dim=1, keepdim=True).clamp_min(1e-6)
        taint_certificate = (states * taint_score.unsqueeze(-1)).sum(dim=1) / taint_denom

        logits = self.classifier(certificate)
        return TaintLedgerOutput(
            logits=logits,
            certificate=certificate,
            taint_certificate=taint_certificate,
            type_probs=type_probs,
            ledger=ledger,
            purity=purity,
        )


def hsic_rbf(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    def kernel(a: torch.Tensor) -> torch.Tensor:
        dist = torch.cdist(a, a).pow(2)
        return torch.exp(-dist / (2 * sigma * sigma))

    n = x.size(0)
    if n <= 1:
        return x.new_tensor(0.0)
    h = torch.eye(n, device=x.device) - 1.0 / n
    kx = h @ kernel(x) @ h
    ky = h @ kernel(y) @ h
    return (kx * ky).sum() / ((n - 1) ** 2)


def taintledger_loss(
    model: TypedIntervalTransportEncoder,
    batch: Dict[str, torch.Tensor],
    policy_views: Optional[List[Dict[str, torch.Tensor]]] = None,
    alpha: float = 0.5,
    beta: float = 0.5,
    gamma: float = 0.2,
    eta: float = 0.5,
    rho: float = 0.3,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    out = model(
        batch["values"],
        batch["times"],
        batch["variables"],
        batch["mask"],
        batch["valid"],
    )
    labels = batch["labels"]
    loss_cls = F.cross_entropy(out.logits, labels)

    # Weak supervision from the counterfactual edit compiler.
    type_targets = batch["type_targets"].float()
    loss_type = F.binary_cross_entropy(out.type_probs, type_targets)

    novelty = batch["novelty_targets"].float()
    value_prob = out.type_probs[..., TYPE_V]
    taint_prob = (
        out.type_probs[..., TYPE_M]
        + out.type_probs[..., TYPE_C]
        + out.type_probs[..., TYPE_P]
    )
    loss_value_release = (
        F.binary_cross_entropy(value_prob, novelty)
        + F.relu(taint_prob - value_prob - 0.1).mul(novelty).mean()
    )

    loss_cf = out.logits.new_tensor(0.0)
    loss_unit = out.logits.new_tensor(0.0)
    if policy_views:
        fact_ledger = out.ledger[:, -1].detach()
        fact_v_cert = out.ledger[:, -1, TYPE_V].detach()
        for view in policy_views:
            cf = model(
                view["values"],
                view["times"],
                view["variables"],
                view["mask"],
                view["valid"],
            )
            cf_ledger = cf.ledger[:, -1].clamp_min(1e-6)
            base_ledger = fact_ledger.clamp_min(1e-6)
            loss_cf = loss_cf + F.kl_div(
                cf_ledger.log(),
                base_ledger,
                reduction="batchmean",
            )

            # Policy-only unit tests must not create additional value certificate.
            cf_v_cert = cf.ledger[:, -1, TYPE_V]
            loss_unit = loss_unit + F.relu(cf_v_cert - fact_v_cert - 0.03).mean()

        loss_cf = loss_cf / len(policy_views)
        loss_unit = loss_unit / len(policy_views)

    # Main logits should not be statistically explained by high-taint certificate.
    loss_taint = hsic_rbf(out.logits, out.taint_certificate.detach())

    loss = (
        loss_cls
        + alpha * loss_type
        + beta * loss_cf
        + gamma * loss_taint
        + eta * loss_value_release
        + rho * loss_unit
    )
    metrics = {
        "loss_cls": loss_cls.detach(),
        "loss_type": loss_type.detach(),
        "loss_cf": loss_cf.detach(),
        "loss_taint": loss_taint.detach(),
        "loss_value_release": loss_value_release.detach(),
        "loss_unit": loss_unit.detach(),
        "mean_value_ledger": out.ledger[:, -1, TYPE_V].mean().detach(),
        "mean_policy_taint": (
            out.ledger[:, -1, TYPE_M]
            + out.ledger[:, -1, TYPE_C]
            + out.ledger[:, -1, TYPE_P]
        ).mean().detach(),
    }
    return loss, metrics
```

## 4. Taint Unit-Test Collator 草稿

```python
import torch


class TaintLedgerCollator:
    def __init__(self, max_views: int = 4):
        self.max_views = max_views

    def __call__(self, examples):
        batch = self.pack_fact_examples(examples)
        batch["type_targets"] = self.compile_type_targets(batch)
        batch["novelty_targets"] = self.compute_value_novelty(batch)
        batch["policy_views"] = self.make_policy_unit_tests(batch)
        return batch

    def compile_type_targets(self, batch):
        values = batch["values"]
        mask = batch["mask"].float()
        valid = batch["valid"].float()
        times = batch["times"]
        dt = torch.zeros_like(times)
        dt[:, 1:] = (times[:, 1:] - times[:, :-1]).clamp_min(0.0)

        target = values.new_zeros(values.size(0), values.size(1), 5)
        value_delta = values.diff(dim=1, prepend=values[:, :1]).abs().amax(dim=-1)
        target[..., TYPE_V] = (value_delta > value_delta.quantile(0.7)).float() * valid
        target[..., TYPE_H] = (dt > dt[valid.bool()].median()).float() * valid
        target[..., TYPE_M] = (mask.sum(dim=-1) == 0).float() * valid

        # Co-observation type: many variables observed at the same timestamp.
        observed_count = mask.sum(dim=-1)
        target[..., TYPE_C] = (observed_count > observed_count.float().mean()).float() * valid

        # Explicit policy edit is filled for counterfactual views; fact path defaults to 0.
        target[..., TYPE_P] = 0.0
        return target.clamp(0, 1)

    def compute_value_novelty(self, batch):
        values = batch["values"]
        valid = batch["valid"].float()
        delta = values.diff(dim=1, prepend=values[:, :1]).abs().amax(dim=-1)
        threshold = delta[valid.bool()].quantile(0.75) if valid.bool().any() else delta.mean()
        return (delta > threshold).float() * valid

    def make_policy_unit_tests(self, batch):
        views = []
        if self.max_views <= 0:
            return views

        # 1. Valid-step / padding perturbation.
        pad_view = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
        pad_view["valid"] = self.random_valid_shift(batch["valid"])
        views.append(pad_view)

        # 2. Mask geometry perturbation without changing observed values.
        if len(views) < self.max_views:
            mask_view = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
            mask_view["mask"] = self.shuffle_mask_within_sample(batch["mask"])
            views.append(mask_view)

        # 3. Elapsed-time dilation preserving event order and values.
        if len(views) < self.max_views:
            time_view = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
            time_view["times"] = self.dilate_time_gaps(batch["times"], batch["valid"])
            views.append(time_view)

        # 4. Panel split / co-observation perturbation placeholder.
        if len(views) < self.max_views:
            panel_view = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
            panel_view["variables"] = torch.roll(batch["variables"], shifts=1, dims=1)
            views.append(panel_view)
        return views

    def random_valid_shift(self, valid):
        shifted = valid.clone()
        if valid.size(1) > 2:
            shifted[:, -1] = 0
            shifted[:, 0] = valid[:, 0]
        return shifted

    def shuffle_mask_within_sample(self, mask):
        out = mask.clone()
        for b in range(mask.size(0)):
            perm = torch.randperm(mask.size(1), device=mask.device)
            out[b] = mask[b, perm]
        return out

    def dilate_time_gaps(self, times, valid):
        dt = torch.zeros_like(times)
        dt[:, 1:] = (times[:, 1:] - times[:, :-1]).clamp_min(0.0)
        scale = torch.linspace(0.75, 1.75, steps=times.size(1), device=times.device)
        new_dt = dt * scale.unsqueeze(0) * valid.float()
        return new_dt.cumsum(dim=1)

    def pack_fact_examples(self, examples):
        raise NotImplementedError("Dataset-specific padding and tensorization live here.")
```

## 5. 实验切入点

1. **Policy leakage unit tests**
   - 训练 mask-only / valid-step-only / co-observation-only probe。
   - 报告 probe AUPRC 与主模型 taint report 的相关性。

2. **Cross-policy robustness**
   - routine fixed-grid、alarm burst、panel pack、panel split、low-duty thinning、padding shift。
   - 指标：AUROC/AUPRC、ECE、cross-policy logit drift、`V` certificate drift、`M/C/P` taint mass。

3. **与 MASCIT / ALPHABET 的公平对照**
   - MASCIT-style mask-aware SSM：验证 mask geometry 是否强预测。
   - ALPHABET-style interval recurrence：验证 elapsed-time transport 是否被 policy taint 污染。
   - Do-TaintLedger：验证 typed transport 是否在保持性能的同时降低 policy taint leakage。

4. **消融**
   - 去掉 type ledger。
   - 去掉 policy unit tests。
   - 去掉 value release。
   - 把 typed readout 换成普通 pooling。
   - 把 typed transport 换成双分支 state/policy encoder，检验是否真的需要逐层账本。

## 6. 预期创新性

1. **从采样去偏转向信息流类型检查**：历史方案多在表示、概率、几何、证明、证据单元或校准层面处理偏移；Do-TaintLedger 直接约束分类 logit 的计算路径类型。
2. **把 MASCIT 的 mask geometry 风险变成 unit-test 机制**：不是简单排斥 mask，而是将 mask/valid-step/padding 标记为可审计 taint，阻止其伪装成 value evidence。
3. **把 ALPHABET 的 interval transport 改造成 typed transport**：保留稳定 elapsed-time 更新的优点，但让 elapsed time 的生理持续性与采样政策间隔在账本中可区分。
4. **避免历史双分支惯性**：没有 state encoder / policy encoder 的命名式分离，而是每个 token、每层 transport、每次 readout 都携带同一份可微类型账本。
5. **解释可落地**：输出 `taint_report`，能定位哪些变量、时间段、mask pattern 或 panel co-observation 污染了分类证据。

## 7. 一句话投稿卖点

**Do-TaintLedger Typed Transport 首次把非规则采样时间序列分类中的 sampling-policy shift 表述为“采样制度信息在模型计算图中越权流向类别 logit”的类型安全问题，通过 interval-aware typed transport、可微 taint ledger、policy unit-test collator 与 value-dominant certificate readout，让分类器不仅在反事实采样下输出稳定，更能逐层证明自己的预测证据来自病理数值语义，而不是来自 mask geometry、valid-step、padding、panel 联测或医院采样编辑。**
