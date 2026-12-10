# Title: Do-AnswerLock Interrogation Firewall：面向采样策略偏移的测量问答契约分类器

## 0. 强制读取记录与思维黑名单

### 已读取与检索材料

- 已检索 `my_work_summary.md`、`*summary*.md`、`*work*.md` 与中文 `*总结*.md`：当前仓库仍未检出 `my_work_summary.md`，因此本轮以自动化记忆、仓库内全部 `ideas/Idea_Proposal_*.md`、`paper_daily.md` 与近期日期版 `paper_daily_2026-12-08.md`、`paper_daily_2026-12-09.md` 作为去重与灵感来源。
- 已读取自动化记忆 `MEMORIES.md`，其中记录了更早但当前仓库未完全落盘的历史 proposal 核心机制。
- 已抽取当前仓库 45 份历史 proposal 标题与核心方法段，覆盖 `Do-Hazard Nullifier` 至 `Do-TaintLedger Typed Transport`。
- 已读取近期 paper daily 的核心新增对象：
  - **LogSig-SSM**：多尺度 log-signature 压缩能高效保留不规则路径几何，但 signature token 仍可能混入 observation policy trace。
  - **Measurement-Triggered Channel Memories**：按通道测量触发 slot 更新，说明 trigger timing、slot age、presence pattern 本身足以携带强预测信号。
  - **MASCIT**：mask geometry、valid-step 与 padding 在自然不规则分类中可成为强 baseline。
  - **ALPHABET**：interval-aware recurrence 提供稳定、可审计的 elapsed-time 更新接口，但 modal descriptor 也可能吸收采样政策。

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
13. log-signature 或 policy-word signature 作为核心表示、shuffle algebra counterterm、频域掩码对比学习、mask-only adversarial branch。

### 本轮正交性声明

Do-AnswerLock 不再把采样偏移处理为“表示不变”“状态-政策双分支”“类型账本”或“频域/几何证据筛选”。它把每个测量事件拆成两个因果角色：

```text
Question: 医院/设备/医生在某个时间问了哪个通道？
Answer: 这个通道返回了什么数值新息？
```

采样策略偏移主要改变 Question 分布；病理分类应该由 Answer 中的语义新息驱动。核心创新是建立 **测量问答契约**：Question token 可以帮助形成无监督的预期值与不确定性，但不能直接写入分类记忆；Answer token 只有在相对 Question-conditioned prior 产生可校准 value innovation 时，才被锁定为可分类证据。

## 1. Motivation: 为什么这个结合能解决采样偏移问题

近期 paper daily 给出一个非常清晰的风险链条：

- MASCIT 说明 mask、valid-step、padding 这些“问没问”的几何已经能强预测标签；
- Measurement-Triggered Channel Memories 进一步表明，通道 slot 什么时候被触发、多久未测、是否曾被测，本身就是强信号；
- LogSig-SSM 和 ALPHABET 都提供了高效的连续时间路径压缩/传输机制，但它们默认把观测到的路径当作输入事实，难以区分“病程真的变了”与“医院只是改变了询问频率和询问对象”。

传统反事实采样增强通常对同一病程生成多套 views，然后约束 logits 或 hidden state 一致。问题是，模型仍可能在内部把 question pattern 编码成类别捷径，只是在训练 recipes 上被平均掉。最新的 Do-TaintLedger 已经把这个问题表述为信息流类型污染；本轮进一步换一个更具体、可实现且正交的角度：**测量事件不是一个原子 token，而是一对临床问答动作**。

在 ICU 或可穿戴场景中，`lactate at 04:00 = 4.8` 同时包含两件事：

1. 医生/协议在 04:00 选择询问 lactate，这可能是 workflow、资源、alarm、医院习惯；
2. lactate 回答为 4.8，这才是生理状态证据。

如果两个医院对同样病人有不同 measurement policy，Question 序列会大幅变化；但 Answer 的创新部分仍应尽量对齐。Do-AnswerLock 的目标就是让分类器只通过 Answer-locked memory 读出风险，同时用 Question stream 做无监督 calibration、uncertainty 和反事实单元测试。

## 2. Methodology: 具体修改点

### 2.1 改 Dataloader：Question-Answer Intervention Collator

原始不规则事件：

```text
e_i = (t_i, variable_i, value_i, mask_i, quality_i)
```

被拆成：

```text
q_i = (t_i, variable_i, observed_flag_i, quality_i, local_context_i)
a_i = (t_i, variable_i, value_i)  # 仅当 value 被真实观测时存在
```

collator 额外生成三类反事实单元测试：

1. **Question-only edit**
   - 插入/删除/重排测量请求；
   - 保持所有真实 value answer 不变；
   - 检查 logits 不应随“问法”漂移。

2. **Delayed-answer edit**
   - 把 question time 与 answer arrival time 分离；
   - 用于模拟 pending、lab turnaround time、设备同步上传；
   - 检查分类记忆只在 answer 到达时写入，而不是在 question 出现时提前写入。

3. **Cross-patient question swap**
   - 在同一 batch 内交换 question skeleton，但保留本人的 answer stream；
   - 迫使模型不能把某个医院/设备的询问节律当作病理标签。

返回 batch：

```python
{
    "times": Tensor[B, T],
    "variables": Tensor[B, T],
    "values": Tensor[B, T],
    "observed": Tensor[B, T],
    "quality": Tensor[B, T],
    "valid": Tensor[B, T],
    "labels": Tensor[B],
    "question_views": List[Dict[str, Tensor]],
    "answer_views": List[Dict[str, Tensor]],
}
```

### 2.2 改 Encoder：Answer-Locked Channel Memory

Do-AnswerLock 保留 measurement-triggered memory 的“通道事件触发”思想，但改变写入权限：

- Question encoder 只能更新 `query_context`，用于预测该通道在该时刻的 expected answer distribution；
- Answer innovation encoder 计算真实 answer 相对预测分布的标准化新息；
- 只有 answer innovation 可以写入 `class_memory`；
- classifier 只读取 `class_memory`，不读取 query_context、mask summary 或 slot age。

形式化：

```text
q_state_i = QEncoder(t_i, variable_i, observed_i, quality_i, history_q)
mu_i, sigma_i = PriorHead(q_state_i, detached_answer_history)
r_i = (value_i - mu_i) / sigma_i
answer_token_i = AEncoder(variable_i, r_i, value_i, semantic_time_i)
class_memory_i = GRU(class_memory_{i-1}, answer_token_i)  # only if observed_i = 1
logits = Classifier(pool(class_memory))
```

关键不是“把 policy branch 对抗去除”，而是 **把问询动作降级为预测 answer 的上下文，不能直接成为分类输入**。如果某个 question pattern 确实代表真实临床关注度，它也必须通过后续 answer innovation 被释放；没有 answer 的 question 只能增加不确定性或触发拒识，不能直接推高风险 logit。

### 2.3 改 Loss：Question Silence + Answer Innovation Covenant

总损失：

```text
L = L_cls
  + alpha * L_answer_nll
  + beta  * L_question_silence
  + gamma * L_question_intervention
  + eta   * L_delayed_answer_lock
  + rho   * L_swap_covenant
```

#### A. 分类损失 `L_cls`

只使用 Answer-locked memory：

```text
L_cls = CE(Classifier(class_memory), y)
```

#### B. Answer prior calibration `L_answer_nll`

Question stream 不是被丢弃，而是必须解释“在这个时刻问这个变量时，answer 应该分布在哪里”：

```text
L_answer_nll = GaussianNLL(value_i; mu_i, sigma_i)
```

这让 question encoder 学到测量条件、单位、通道差异和时间上下文，但它的监督来自 value likelihood，而不是 label。

#### C. Question silence `L_question_silence`

训练一个 query-only diagnostic classifier `g_q` 读取 question summary。与普通 adversarial branch 不同，这里不通过梯度反转让主表示混淆环境，而是显式要求 query-only posterior 接近训练集类别先验：

```text
L_question_silence = KL(g_q(question_summary) || class_prior)
```

同时记录 query-only AUPRC 作为 leakage diagnostic。如果 query-only AUPRC 很高，说明数据集采样政策本身可预测标签；但主分类器仍不能直接读取这条路径。

#### D. Question intervention invariance `L_question_intervention`

对 question-only edit：

```text
L_question_intervention =
    || logits_fact - logits_question_edit ||_2^2
```

这里不要求所有反事实采样 views 都一致；只要求 **answer stream 没变时**，改变 question skeleton 不改变分类。

#### E. Delayed answer lock `L_delayed_answer_lock`

在 pending 或 lab delay 视图中，question 先出现但 answer 晚到。要求风险 logit 的主要跳变发生在 answer arrival 附近：

```text
L_delayed_answer_lock =
    ReLU(jump_before_answer - jump_after_answer - margin)
```

这直接针对 measurement-triggered memory 中的一个漏洞：模型可能在“某项检查被下单”时就提前写入风险，而不是等待数值返回。

#### F. Cross-patient question swap covenant `L_swap_covenant`

将 batch 内 question skeleton 互换、answer stream 保持本人不变：

```text
L_swap_covenant =
    || logits_fact - logits_swapped_question ||_1
```

若模型预测随他人的 question skeleton 改变，说明分类通道仍在读 sampling policy。

### 2.4 推理阶段

模型输出：

```text
prediction, confidence, qa_report
```

`qa_report` 包含：

- question-only diagnostic risk；
- answer innovation top-k；
- delayed-answer suspicious jumps；
- question intervention sensitivity；
- answer coverage insufficiency warning。

这样既不否认 informative sampling 的存在，也不让 informative sampling 直接成为类别证据：它必须通过 calibrated answer innovation 被释放。

## 3. Code Draft: PyTorch 核心模块草稿

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class AnswerLockOutput:
    logits: torch.Tensor
    query_logits: torch.Tensor
    value_mu: torch.Tensor
    value_logvar: torch.Tensor
    innovations: torch.Tensor
    class_states: torch.Tensor
    question_summary: torch.Tensor
    jump_trace: torch.Tensor


class QuestionEncoder(nn.Module):
    """Encodes the act of asking for a measurement, not the measurement value."""

    def __init__(self, num_variables: int, hidden_dim: int):
        super().__init__()
        self.var_emb = nn.Embedding(num_variables, hidden_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.mix = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.rnn = nn.GRUCell(hidden_dim, hidden_dim)

    def forward(
        self,
        times: torch.Tensor,
        variables: torch.Tensor,
        observed: torch.Tensor,
        quality: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        bsz, steps = times.shape
        h = times.new_zeros(bsz, self.rnn.hidden_size)
        states: List[torch.Tensor] = []
        delta_t = torch.zeros_like(times)
        delta_t[:, 1:] = (times[:, 1:] - times[:, :-1]).clamp_min(0.0)

        for i in range(steps):
            time_feat = torch.stack(
                [
                    delta_t[:, i],
                    torch.log1p(delta_t[:, i].clamp_min(0.0)),
                    observed[:, i].float(),
                    quality[:, i].float(),
                ],
                dim=-1,
            )
            token = self.mix(
                torch.cat(
                    [self.var_emb(variables[:, i]), self.time_proj(time_feat)],
                    dim=-1,
                )
            )
            h_next = self.rnn(token, h)
            h = torch.where(valid[:, i].bool().unsqueeze(-1), h_next, h)
            states.append(h)
        return torch.stack(states, dim=1)


class AnswerInnovationEncoder(nn.Module):
    def __init__(self, num_variables: int, hidden_dim: int):
        super().__init__()
        self.var_emb = nn.Embedding(num_variables, hidden_dim)
        self.prior = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )
        self.answer_proj = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        values: torch.Tensor,
        variables: torch.Tensor,
        question_states: torch.Tensor,
        answer_context: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        var_h = self.var_emb(variables)
        # Detach the answer context in the prior so label gradients cannot train
        # question states to become a shortcut into the classifier.
        prior_in = torch.cat([question_states, answer_context.detach()], dim=-1)
        prior_params = self.prior(prior_in)
        mu = prior_params[..., 0]
        logvar = prior_params[..., 1].clamp(-8.0, 6.0)
        std = torch.exp(0.5 * logvar).clamp_min(1e-4)
        innovation = (values - mu) / std
        answer_feat = torch.stack(
            [values, innovation, innovation.abs().clamp_max(10.0)],
            dim=-1,
        )
        token = self.answer_proj(torch.cat([var_h, answer_feat], dim=-1))
        return token, mu, logvar, innovation


class AnswerLockedMemory(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.cell = nn.GRUCell(hidden_dim, hidden_dim)

    def forward(
        self,
        answer_tokens: torch.Tensor,
        observed: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, steps, hidden_dim = answer_tokens.shape
        h = answer_tokens.new_zeros(bsz, hidden_dim)
        states: List[torch.Tensor] = []
        jumps: List[torch.Tensor] = []
        for i in range(steps):
            can_write = (observed[:, i] > 0) & (valid[:, i] > 0)
            h_next = self.cell(answer_tokens[:, i], h)
            jump = (h_next - h).norm(dim=-1)
            h = torch.where(can_write.unsqueeze(-1), h_next, h)
            states.append(h)
            jumps.append(torch.where(can_write, jump, jump.new_zeros(jump.shape)))
        return torch.stack(states, dim=1), torch.stack(jumps, dim=1)


class DoAnswerLockClassifier(nn.Module):
    def __init__(self, num_variables: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.question = QuestionEncoder(num_variables, hidden_dim)
        self.answer = AnswerInnovationEncoder(num_variables, hidden_dim)
        self.memory = AnswerLockedMemory(hidden_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_classes),
        )
        self.query_probe = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> AnswerLockOutput:
        times = batch["times"]
        variables = batch["variables"]
        values = batch["values"]
        observed = batch["observed"]
        quality = batch.get("quality", torch.ones_like(values))
        valid = batch["valid"]

        question_states = self.question(times, variables, observed, quality, valid)

        # Prefix answer context comes only from previous answer-locked states.
        zero_context = question_states.new_zeros(
            question_states.size(0),
            1,
            question_states.size(-1),
        )
        answer_context = torch.cat([zero_context, question_states[:, :-1].detach()], dim=1)

        answer_tokens, mu, logvar, innovation = self.answer(
            values,
            variables,
            question_states,
            answer_context,
        )
        class_states, jump_trace = self.memory(answer_tokens, observed, valid)

        weights = (observed.float() * valid.float()).unsqueeze(-1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        pooled = (class_states * weights).sum(dim=1) / denom
        logits = self.classifier(pooled)

        q_weights = valid.float().unsqueeze(-1)
        q_summary = (question_states.detach() * q_weights).sum(dim=1)
        q_summary = q_summary / q_weights.sum(dim=1).clamp_min(1.0)
        query_logits = self.query_probe(q_summary)

        return AnswerLockOutput(
            logits=logits,
            query_logits=query_logits,
            value_mu=mu,
            value_logvar=logvar,
            innovations=innovation,
            class_states=class_states,
            question_summary=q_summary,
            jump_trace=jump_trace,
        )


def gaussian_nll(
    values: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    observed: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    mask = (observed.float() * valid.float()).clamp(0, 1)
    nll = 0.5 * (logvar + (values - mu).pow(2) / logvar.exp().clamp_min(1e-6))
    return (nll * mask).sum() / mask.sum().clamp_min(1.0)


def prior_kl_to_class_prior(
    query_logits: torch.Tensor,
    class_prior: torch.Tensor,
) -> torch.Tensor:
    log_q = F.log_softmax(query_logits, dim=-1)
    p = class_prior.to(query_logits.device).clamp_min(1e-6)
    p = p / p.sum()
    return F.kl_div(log_q, p.expand_as(log_q), reduction="batchmean")


def do_answerlock_loss(
    model: DoAnswerLockClassifier,
    batch: Dict[str, torch.Tensor],
    class_prior: torch.Tensor,
    question_views: Optional[List[Dict[str, torch.Tensor]]] = None,
    delayed_views: Optional[List[Dict[str, torch.Tensor]]] = None,
    swapped_question_view: Optional[Dict[str, torch.Tensor]] = None,
    alpha: float = 0.2,
    beta: float = 0.5,
    gamma: float = 0.5,
    eta: float = 0.3,
    rho: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    out = model(batch)
    labels = batch["labels"]
    loss_cls = F.cross_entropy(out.logits, labels)
    loss_nll = gaussian_nll(
        batch["values"],
        out.value_mu,
        out.value_logvar,
        batch["observed"],
        batch["valid"],
    )
    loss_q_silence = prior_kl_to_class_prior(out.query_logits, class_prior)

    loss_q_inv = out.logits.new_tensor(0.0)
    if question_views:
        for view in question_views:
            cf = model(view)
            loss_q_inv = loss_q_inv + F.mse_loss(cf.logits, out.logits.detach())
        loss_q_inv = loss_q_inv / len(question_views)

    loss_delay = out.logits.new_tensor(0.0)
    if delayed_views:
        for view in delayed_views:
            delayed = model(view)
            answer_arrival = view["observed"].float() * view["valid"].float()
            before_mask = view.get("pre_answer_window", 1.0 - answer_arrival)
            after_mask = answer_arrival
            before_jump = (delayed.jump_trace * before_mask).sum(dim=1)
            before_jump = before_jump / before_mask.sum(dim=1).clamp_min(1.0)
            after_jump = (delayed.jump_trace * after_mask).sum(dim=1)
            after_jump = after_jump / after_mask.sum(dim=1).clamp_min(1.0)
            loss_delay = loss_delay + F.relu(before_jump - after_jump + 0.05).mean()
        loss_delay = loss_delay / len(delayed_views)

    loss_swap = out.logits.new_tensor(0.0)
    if swapped_question_view is not None:
        swapped = model(swapped_question_view)
        loss_swap = F.l1_loss(swapped.logits, out.logits.detach())

    loss = (
        loss_cls
        + alpha * loss_nll
        + beta * loss_q_silence
        + gamma * loss_q_inv
        + eta * loss_delay
        + rho * loss_swap
    )
    metrics = {
        "loss_cls": loss_cls.detach(),
        "loss_answer_nll": loss_nll.detach(),
        "loss_question_silence": loss_q_silence.detach(),
        "loss_question_intervention": loss_q_inv.detach(),
        "loss_delayed_answer_lock": loss_delay.detach(),
        "loss_swap_covenant": loss_swap.detach(),
        "mean_abs_innovation": (
            out.innovations.abs() * batch["observed"].float()
        ).sum().detach() / batch["observed"].float().sum().clamp_min(1.0),
    }
    return loss, metrics
```

## 4. Question-Answer Collator 草稿

```python
import torch


class QuestionAnswerInterventionCollator:
    def __init__(self, max_question_views: int = 3):
        self.max_question_views = max_question_views

    def __call__(self, examples):
        batch = self.pack_examples(examples)
        batch["question_views"] = self.make_question_only_edits(batch)
        batch["delayed_views"] = self.make_delayed_answer_edits(batch)
        batch["swapped_question_view"] = self.make_cross_patient_question_swap(batch)
        return batch

    def make_question_only_edits(self, batch):
        views = []
        if self.max_question_views <= 0:
            return views

        # 1. Shuffle question times and variables while keeping answer values aligned.
        view = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
        for b in range(batch["times"].size(0)):
            perm = torch.randperm(batch["times"].size(1), device=batch["times"].device)
            view["times"][b] = batch["times"][b, perm].sort().values
            view["variables"][b] = batch["variables"][b, perm]
            view["quality"][b] = batch["quality"][b, perm]
        views.append(view)

        # 2. Insert null questions by toggling observed off for selected positions.
        if len(views) < self.max_question_views:
            null_view = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
            keep_answer = torch.rand_like(batch["observed"].float()) > 0.2
            null_view["observed"] = batch["observed"] * keep_answer.long()
            views.append(null_view)

        # 3. Perturb quality / request context without touching values.
        if len(views) < self.max_question_views:
            quality_view = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
            noise = 0.25 * torch.randn_like(batch["quality"].float())
            quality_view["quality"] = (batch["quality"].float() + noise).clamp(0.0, 1.0)
            views.append(quality_view)
        return views

    def make_delayed_answer_edits(self, batch):
        view = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
        if batch["values"].size(1) > 2:
            view["values"] = torch.roll(batch["values"], shifts=1, dims=1)
            view["observed"] = torch.roll(batch["observed"], shifts=1, dims=1)
            view["pre_answer_window"] = 1.0 - view["observed"].float()
        return [view]

    def make_cross_patient_question_swap(self, batch):
        view = {k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()}
        if batch["times"].size(0) <= 1:
            return view
        perm = torch.roll(torch.arange(batch["times"].size(0), device=batch["times"].device), 1)
        # Swap question skeleton only.
        for key in ["times", "variables", "quality", "valid"]:
            view[key] = batch[key][perm].clone()
        # Keep the patient's own answers and labels.
        view["values"] = batch["values"].clone()
        view["observed"] = batch["observed"].clone()
        view["labels"] = batch["labels"].clone()
        return view

    def pack_examples(self, examples):
        raise NotImplementedError("Dataset-specific padding and tensorization live here.")
```

## 5. 与当前“采样解耦/反事实干预”框架的结合方式

1. **Dataloader 层**
   - 现有 counterfactual sampler 不再只生成完整增强序列；
   - 改为生成 question-only、delayed-answer、question-swap 三类 intervention views；
   - 每个 view 保留 answer identity，用于判断是否只有采样问法改变。

2. **Encoder 层**
   - 原始 event encoder 替换为 `QuestionEncoder + AnswerInnovationEncoder + AnswerLockedMemory`；
   - question stream 负责 unsupervised answer prior；
   - answer stream 负责分类记忆写入。

3. **Loss 层**
   - 原 consistency loss 替换为更窄的 `question_intervention invariance`；
   - 只在 answer 不变的反事实中要求稳定，避免低采样率确实丢失 answer 时的过度鲁棒；
   - 新增 delayed-answer lock，专门打击“检查下单即风险升高”的 shortcut。

## 6. 实验切入点

1. **Question-only leakage diagnostic**
   - 训练 query-only probe；
   - 报告 AUPRC/AUROC、ECE 与主模型错误相关性；
   - 对比 MASCIT-style mask/order baseline。

2. **Cross-policy robustness**
   - routine schedule、alarm burst、panel pack/split、device duty-cycle、lab delay、padding shift；
   - 指标：AUROC/AUPRC、logit drift、question sensitivity、delayed-answer jump ratio。

3. **Answer innovation audit**
   - top-k innovation 是否对应真实临床数值变化；
   - question-only edit 后 top-k answer innovation 是否稳定；
   - 无 answer 的高风险 question 是否被拒识或降低 confidence。

4. **对比方法**
   - Measurement-Triggered Channel Memories：检验原始触发记忆是否读 question shortcut；
   - LogSig-SSM / ALPHABET：检验路径压缩和 interval recurrence 是否在 policy edits 下漂移；
   - Do-TaintLedger：对比类型账本审计与问答契约隔离的鲁棒性和可解释性。

5. **消融**
   - 去掉 answer prior calibration；
   - 去掉 question silence；
   - 去掉 delayed-answer lock；
   - 允许 question states 进入 classifier；
   - 把 answer innovation 换成 raw value token。

## 7. 预期创新性

1. **从采样去偏转向测量问答因果拆分**：历史方案多在表示、概率、几何、证明、类型账本或读出层处理偏移；Do-AnswerLock 直接重定义测量事件的因果结构。
2. **精确吸收 Measurement-Triggered Channel Memories 的风险点**：不否定触发式更新，但把“触发”降级为 question prior，把分类写入锁定在 answer innovation。
3. **避免 state-policy 双分支惯性**：没有 policy encoder/classifier 进入主路径；question stream 只服务于 answer likelihood、unit test 和报告。
4. **比普通一致性更少误伤**：只在 answer 不变时要求 logits 稳定；当采样策略真的导致 answer 缺失时，模型可以输出 coverage insufficiency，而不是硬对齐。
5. **解释接口直观**：审稿人和临床用户都能理解“模型是否因为检查被下单而预测高风险，还是因为检查结果异常而预测高风险”。

## 8. 一句话投稿卖点

**Do-AnswerLock Interrogation Firewall 首次把非规则采样时间序列分类中的 sampling-policy shift 表述为“测量问询动作与数值回答证据的因果混淆”问题，通过 question-answer intervention collator、answer-conditioned prior calibration、answer-locked classification memory、question silence 与 delayed-answer lock，使模型在跨医院/跨设备采样策略改变时只让真实数值新息写入风险分类，而不是让 mask、slot age、valid-step、检查下单或通道触发节律偷渡成类别捷径。**
