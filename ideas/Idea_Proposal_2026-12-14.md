# Title: Do-Reciprocal Bridge Clamp：面向采样策略偏移的反事实互惠桥钳制分类器

## 0. 强制读取记录与思维黑名单

### 已读取材料

- 已尝试读取 `my_work_summary.md`：当前仓库未检出该文件。
- 已扩大检索 `*summary*.md`、`*Summary*.md`、`*work*.md`、`*work*summary*.md` 与中文 `*总结*.md`：当前仓库未发现可替代工作总结文件。
- 已读取自动化记忆 `MEMORIES.md`，其中记录了历史 proposal 的长期黑名单与多轮任务均未发现 `my_work_summary.md` 的事实。
- 已读取/抽取当前仓库 `ideas/Idea_Proposal_*.md` 的全部历史提案标题、黑名单、核心方法段与近期正文，覆盖 `Do-Hazard Nullifier` 至 `Do-GainLicense Assimilation Clamp` 的已落盘方案。
- 已读取 `paper_daily.md` 最新段落，重点纳入：
  - **TIDES**：选择性 SSM 中保留真实物理时间间隔 `Delta`，提示 state propagation 不应把真实时间外推交给普通 learned time gate。
  - **HeteroNet**：observation / transition / variate profile token 暴露出采样偏移会在 tokenization 阶段进入 transition 与 profile 统计。
  - **OPERA**：observation-process descriptor 可显式量化 monitoring amount、timing、variable selection，但若直接做 residual logit 可能放大跨院采样制度。
  - **NBSF**：event-time cross-variable assimilation 很重要，但同化增益可能把“为何测这个变量”的政策信号传播到未观测变量 belief。
  - **Measurement-Triggered Channel Memories / MASCIT / ALPHABET / LogSig-SSM**：均提示 mask geometry、slot trigger、elapsed-time transport 与路径几何可以成为强分类信号，也可能成为采样捷径。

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
14. cross-variable gain license、held-out target utility license、policy non-reactive assimilation clamp。
15. log-signature 或 policy-word signature 作为核心表示、shuffle algebra counterterm、频域掩码对比学习、mask-only adversarial branch。

### 本轮正交性声明

Do-Reciprocal Bridge Clamp 不再问“某个事件能否写入分类记忆”，也不再给跨变量同化发许可证。它关注更底层的时间语义：

> 同一段潜在病程，若从过去向未来过滤与从未来向过去平滑，应该在有真实数值支撑的 bridge segment 上给出互惠一致的状态解释；采样政策可以改变哪些中间点被询问、何时被询问、哪些 transition token 被构造，但不能凭 observation schedule 自己制造一个前后互相支持的病理桥。

因此，本提案把采样偏移表述为 **forward filter 与 backward smoother 之间的 reciprocal bridge tension**。分类器只读取低张力、value-supported 的 bridge certificate；由 routine round、alarm burst、panel pack、valid-step / padding 或 variable profile 造成的单向证据会被钳制在 bridge tension buffer 中，用于诊断而不进入主分类边界。

---

## 1. Motivation: 为什么这个结合能解决采样偏移问题

近期论文给了一个共同但尚未被历史方案直接占用的信号：

- **TIDES** 说明真实物理时间间隔应当作为状态传播的离散化步长，而不是普通 token feature；否则模型很容易把训练医院的 `Delta` 分布学成状态更新规则。
- **HeteroNet** 把 IMTS token 拆成 observation、transition 与 variate profile，说明许多采样捷径在 transition/profile 层面已经形成，而不是等到最终分类头才出现。
- **NBSF** 强调 event-time belief filtering：一个变量的新观测应即时改变其他变量 belief；但这也带来风险，如果“这个变量为什么此刻被测”是医院政策导致的，同化 cascade 会把政策信号扩散到全局 belief。
- **OPERA** 显示 monitoring amount、timing 和 variable selection 的 observation-process descriptor 很有预测力；但这些 descriptor 若直接修正 logit，会把源院流程当成目标院风险证据。

这些机制都很强，但都存在一个共同盲点：它们通常按 **前向时间** 处理事件。采样政策最容易在前向模型中伪装成病程进展：

- 报警后密集复测会让 forward filter 连续收到多个“新事件”，hidden state 被持续推向高风险；
- routine round 会让某些变量在固定时刻出现，transition/profile token 看似稳定；
- panel 同步会让多个变量在同一时间窗内共同进入 belief update；
- pending / 延迟返回会让 question time 与 answer time 错位，前向模型可能提前写入风险。

但如果这些变化只是 observation policy，而不是真实病程，那么从未来观测往回解释同一段病程时，它们不应形成同样强的病理支持。换言之，真正的 state evidence 应该经得起 **过去到未来的 filter** 与 **未来到过去的 smoother** 双向解释；policy-only evidence 往往只在一个时间方向上看起来合理。

**Do-Reciprocal Bridge Clamp (DRBC)** 的核心直觉是：

```text
state-supported evidence:
    forward belief at t  <-->  backward belief at t
    两者在 value innovation 与物理 Delta 下互相解释。

policy-supported shortcut:
    只因某个变量被测、某个 panel 同步、某段 valid-step 变长而单向推高风险；
    backward smoother 无法用真实 value endpoints 支持这次 belief jump。
```

所以，DRBC 不要求不同采样视图 logits 完全一致，也不拆成普通 state-policy 双分支。它只要求：最终分类证据必须来自一条 **reciprocal bridge**，即前向与后向 belief 在相同物理时间段内互相可解释，且桥上的张力由真实数值新息而非 observation schedule 支撑。

---

## 2. Methodology: 具体修改点

### 2.1 改 Dataloader：Reciprocal Bridge Challenge Bank

新增 `ReciprocalBridgeCollator`。原始不规则事件：

```text
e_i = (t_i, variable_i, value_i, observed_i, quality_i)
```

被组织成 bridge challenge：

1. **Factual bridge**
   - 保留真实事件序列；
   - 同时返回正向顺序与反向顺序；
   - 计算每个事件之间的真实物理 `Delta`，不把 index distance 当作时间。

2. **Schedule-only bridge edit**
   - 保持可用 value multiset 和 endpoint values 不变；
   - 改变事件间隔、routine snap、alarm burst、panel pack/split、valid-step / padding；
   - 用于测试 bridge certificate 是否因纯采样日历而改变。

3. **Value-supported bridge edit**
   - 保持 schedule 近似不变；
   - 注入真实可解释的 value novelty，例如阈值跨越、趋势翻转、跨变量端点支持；
   - 该 edit 允许 bridge certificate 改变。

4. **Endpoint holdout challenge**
   - 遮蔽中间若干事件；
   - forward filter 只看左端点与历史，backward smoother 只看右端点与未来；
   - 要求中间 belief bridge 能预测被遮蔽 value，而不是只预测“会不会被测”。

关键区别：

- 不做 logits consistency；
- 不给跨变量同化发许可证；
- 不把 OPERA descriptor 输入 classifier；
- 不做 answer-lock 的 question/answer 写入权限；
- 不使用 conformal、privacy、jury、taint ledger 或 witness posterior。

### 2.2 改 Encoder：TIDES-style Forward / Backward Reciprocal Belief Encoder

DRBC 使用两个共享参数但方向相反的物理时间 SSM：

```text
f_i = ForwardSSM(e_1 ... e_i, Delta_i)
b_i = BackwardSSM(e_T ... e_i, Delta_i^rev)
```

传播遵守 TIDES 的原则：

```text
tilde_Delta = real_Delta
```

也就是说，真实物理时间只通过状态离散化进入模型；输入依赖性放在 value update、decay rate 和 readout gate 上，而不允许 learned step gate 把训练医院的采样节律替换成自己的伪时间。

### 2.3 Bridge Tension：前后信念互惠张力

对每个事件或 bridge segment，计算：

```text
mu_f, var_f = ForwardBeliefHead(f_i)
mu_b, var_b = BackwardBeliefHead(b_i)
tension_i  = KL(N(mu_f, var_f) || N(mu_b, var_b))
           + KL(N(mu_b, var_b) || N(mu_f, var_f))
```

同时计算 value innovation support：

```text
support_i = ValueInnovationHead(value_i, variable_i, quality_i, mu_f, mu_b)
```

如果一个 bridge segment 的 tension 很低，并且 support 来自真实 value novelty，则它产生可分类 certificate：

```text
gate_i = sigmoid(a * support_i - c * tension_i)
bridge_cert = sum_i gate_i * BridgeMixer(f_i, b_i) / (sum_i gate_i + eps)
```

如果 tension 低但 support 也低，说明它可能只是 routine / padding / panel 形成的平滑观测语法；若 tension 高但 support 高，则说明该病程段存在真实突变，允许进入 uncertainty / diagnostic，但需要更多邻近观测确认。

### 2.4 改 Loss：Reciprocal Bridge Discipline

总目标：

```text
L = L_cls
  + lambda_rec  * L_endpoint_reconstruction
  + lambda_ten  * L_policy_tension_clamp
  + lambda_sup  * L_value_support_release
  + lambda_anti * L_schedule_only_anti_certificate
```

#### A. 分类损失 `L_cls`

只使用 bridge certificate 分类：

```text
logits = Classifier(bridge_cert)
L_cls = CE(logits, y)
```

#### B. Endpoint Reconstruction `L_endpoint_reconstruction`

被遮蔽中间事件必须能由 forward/backward bridge 共同预测：

```text
L_endpoint_reconstruction = NLL(value_holdout | BridgePredictor(f_left, b_right, Delta))
```

这不是普通 next-token prediction：它要求同一中间值同时被过去和未来 endpoints 支持，避免只靠“某变量在该政策下常被测”完成预测。

#### C. Policy Tension Clamp `L_policy_tension_clamp`

对 schedule-only edits，value endpoints 不变，因此 low-tension certificate 不应增加：

```text
L_policy_tension_clamp =
  relu(cert_strength(schedule_edit) - cert_strength(factual) - eps)^2
```

注意这里不是约束 logits 一致，而是约束 **可分类桥证书强度** 不得因纯采样日历编辑而变强。

#### D. Value Support Release `L_value_support_release`

对 value-supported edits，如果确实出现阈值跨越或趋势反转，则允许 certificate strength 上升，但要求它伴随 endpoint reconstruction 改善：

```text
L_value_support_release =
  relu(delta_cert - kappa * delta_reconstruction_gain)^2
```

即分类证据增长必须由可预测的 value bridge 改善来支付，而不能由 observation descriptor、mask geometry 或 valid-step 变化支付。

#### E. Schedule-only Anti-Certificate `L_schedule_only_anti_certificate`

训练一个只看 OPERA-style observation descriptor 的 policy probe 预测 bridge gate。DRBC 不做 adversarial reversal，而是直接惩罚主 gate 与 policy-only gate 的一致性：

```text
L_schedule_only_anti_certificate =
  Corr(stopgrad(policy_gate), bridge_gate)^2
```

这不同于 typed taint ledger：我们不追踪每层类型流；只检查最终 bridge gate 是否被 observation-process descriptor 解释。

### 2.5 与当前“采样解耦/反事实干预”框架的结合方式

- 现有 value encoder 改为 forward/backward reciprocal belief encoder。
- 现有 sampling branch 只生成 schedule-only bridge edits 与 OPERA-style descriptors，用于训练 loss 与诊断，不进入分类头。
- 现有 counterfactual intervention 改为 bridge challenge bank：区分 schedule-only edit 与 value-supported edit。
- 推理阶段只需要一次 forward pass 和一次 backward pass；输出：
  - `bridge_cert_strength`：预测有多少来自互惠桥；
  - `mean_bridge_tension`：采样政策是否造成单向解释；
  - `policy_gate_correlation`：证据是否可由 observation descriptor 解释；
  - `uncertain_segments`：哪些时间段需要补采样确认。

---

## 3. Code Draft: PyTorch 核心模块草稿

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    weight = mask.to(dtype=x.dtype)
    while weight.dim() < x.dim():
        weight = weight.unsqueeze(-1)
    return (x * weight).sum(dim=dim) / weight.sum(dim=dim).clamp_min(1.0)


def delta_time(times: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    dt = torch.zeros_like(times)
    dt[:, 1:] = (times[:, 1:] - times[:, :-1]).clamp_min(0.0)
    if times.size(1) > 1:
        dt[:, 0] = dt[:, 1]
    return dt * valid


class PhysicalTimeSSMCell(nn.Module):
    """TIDES-style cell: real Delta drives state transport."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.decay = nn.Parameter(torch.zeros(hidden_dim))
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.gate = nn.Sequential(
            nn.Linear(input_dim + hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.update = nn.GRUCell(hidden_dim, hidden_dim)

    def forward(self, state: torch.Tensor, x: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        # dt: [B], physical elapsed time, not learned pseudo-step.
        decay = torch.exp(-F.softplus(self.decay).unsqueeze(0) * dt.unsqueeze(-1))
        transported = state * decay
        inp = self.in_proj(x)
        candidate = self.update(inp, transported)
        gate = self.gate(torch.cat([x, transported], dim=-1))
        return gate * candidate + (1.0 - gate) * transported


class ReciprocalBeliefEncoder(nn.Module):
    def __init__(self, num_vars: int, hidden_dim: int):
        super().__init__()
        self.var_embed = nn.Embedding(num_vars, hidden_dim)
        self.event_proj = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cell = PhysicalTimeSSMCell(hidden_dim, hidden_dim)
        self.belief = nn.Linear(hidden_dim, 2 * hidden_dim)

    def event_features(self, batch: dict) -> torch.Tensor:
        value = batch["values"]
        times = batch["times"]
        var_id = batch["variables"]
        quality = batch.get("quality", torch.zeros_like(value))
        valid = batch["valid"]

        dt = delta_time(times, valid)
        var_h = self.var_embed(var_id.clamp_min(0))
        x = torch.cat(
            [var_h, value.unsqueeze(-1), torch.log1p(dt).unsqueeze(-1), quality.unsqueeze(-1)],
            dim=-1,
        )
        return self.event_proj(x) * valid.unsqueeze(-1)

    def scan(self, event_h: torch.Tensor, times: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden_dim = event_h.shape
        dt = delta_time(times, valid)
        state = torch.zeros(bsz, hidden_dim, device=event_h.device, dtype=event_h.dtype)
        states = []
        for idx in range(seq_len):
            new_state = self.cell(state, event_h[:, idx], dt[:, idx])
            state = torch.where(valid[:, idx : idx + 1] > 0, new_state, state)
            states.append(state)
        return torch.stack(states, dim=1)

    def forward(self, batch: dict, reverse: bool = False) -> dict:
        event_h = self.event_features(batch)
        times = batch["times"]
        valid = batch["valid"]
        if reverse:
            event_h = torch.flip(event_h, dims=[1])
            times = torch.flip(times, dims=[1])
            valid = torch.flip(valid, dims=[1])

        states = self.scan(event_h, times, valid)
        if reverse:
            states = torch.flip(states, dims=[1])

        raw = self.belief(states)
        mu, raw_logvar = raw.chunk(2, dim=-1)
        logvar = raw_logvar.clamp(-6.0, 4.0)
        return {"states": states, "mu": mu, "logvar": logvar}


def symmetric_gaussian_kl(mu_a: torch.Tensor, logvar_a: torch.Tensor, mu_b: torch.Tensor, logvar_b: torch.Tensor) -> torch.Tensor:
    var_a = logvar_a.exp().clamp_min(1e-6)
    var_b = logvar_b.exp().clamp_min(1e-6)
    kl_ab = 0.5 * (logvar_b - logvar_a + (var_a + (mu_a - mu_b).pow(2)) / var_b - 1.0)
    kl_ba = 0.5 * (logvar_a - logvar_b + (var_b + (mu_a - mu_b).pow(2)) / var_a - 1.0)
    return (kl_ab + kl_ba).sum(dim=-1)


class DoReciprocalBridgeClamp(nn.Module):
    def __init__(self, num_vars: int, hidden_dim: int, num_classes: int, policy_dim: int):
        super().__init__()
        self.encoder = ReciprocalBeliefEncoder(num_vars, hidden_dim)
        self.support_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.bridge_mixer = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.policy_gate = nn.Sequential(
            nn.Linear(policy_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.value_reconstructor = nn.Linear(2 * hidden_dim, 1)

    def encode_bridge(self, batch: dict) -> dict:
        fwd = self.encoder(batch, reverse=False)
        bwd = self.encoder(batch, reverse=True)
        tension = symmetric_gaussian_kl(fwd["mu"], fwd["logvar"], bwd["mu"], bwd["logvar"])

        value = batch["values"]
        quality = batch.get("quality", torch.zeros_like(value))
        observed = batch["observed"]
        support_x = torch.cat(
            [
                fwd["states"],
                bwd["states"],
                value.unsqueeze(-1),
                quality.unsqueeze(-1),
                observed.unsqueeze(-1),
            ],
            dim=-1,
        )
        support = F.softplus(self.support_head(support_x).squeeze(-1))
        gate = torch.sigmoid(1.5 * support - 0.1 * tension) * batch["valid"]

        bridge_token = self.bridge_mixer(torch.cat([fwd["states"], bwd["states"]], dim=-1))
        cert = (bridge_token * gate.unsqueeze(-1)).sum(dim=1) / gate.sum(dim=1, keepdim=True).clamp_min(1.0)
        logits = self.classifier(cert)
        recon = self.value_reconstructor(torch.cat([fwd["states"], bwd["states"]], dim=-1)).squeeze(-1)

        return {
            "logits": logits,
            "certificate": cert,
            "gate": gate,
            "support": support,
            "tension": tension,
            "reconstruction": recon,
        }

    def forward(self, batch: dict) -> dict:
        return self.encode_bridge(batch)

    def training_loss(
        self,
        batch: dict,
        lambda_rec: float = 0.20,
        lambda_ten: float = 0.15,
        lambda_sup: float = 0.10,
        lambda_anti: float = 0.05,
    ) -> dict:
        out = self.forward(batch)
        labels = batch["labels"]
        cls_loss = F.cross_entropy(out["logits"], labels)

        holdout = batch.get("holdout_mask", torch.zeros_like(batch["valid"]))
        rec_raw = F.smooth_l1_loss(out["reconstruction"], batch["values"], reduction="none")
        rec_loss = (rec_raw * holdout).sum() / holdout.sum().clamp_min(1.0)

        policy_losses = []
        for edit in batch.get("schedule_only_views", []):
            edit_out = self.forward(edit)
            factual_strength = out["gate"].sum(dim=1).detach()
            edit_strength = edit_out["gate"].sum(dim=1)
            policy_losses.append(F.relu(edit_strength - factual_strength - 0.05).pow(2).mean())
        tension_loss = torch.stack(policy_losses).mean() if policy_losses else torch.zeros((), device=labels.device)

        release_losses = []
        for edit in batch.get("value_supported_views", []):
            edit_out = self.forward(edit)
            delta_cert = edit_out["gate"].sum(dim=1) - out["gate"].sum(dim=1).detach()
            delta_rec = rec_loss.detach().clamp_min(1e-4)
            release_losses.append(F.relu(delta_cert.mean() - 2.0 * delta_rec).pow(2))
        release_loss = torch.stack(release_losses).mean() if release_losses else torch.zeros((), device=labels.device)

        if "obs_descriptor" in batch:
            p_gate = self.policy_gate(batch["obs_descriptor"]).squeeze(-1)
            b_gate = out["gate"].mean(dim=1)
            p_gate = (p_gate - p_gate.mean()) / p_gate.std().clamp_min(1e-6)
            b_gate = (b_gate - b_gate.mean()) / b_gate.std().clamp_min(1e-6)
            anti_loss = (p_gate * b_gate.detach()).mean().pow(2)
        else:
            anti_loss = torch.zeros((), device=labels.device)

        total = cls_loss + lambda_rec * rec_loss + lambda_ten * tension_loss + lambda_sup * release_loss + lambda_anti * anti_loss
        return {
            "loss": total,
            "cls_loss": cls_loss.detach(),
            "endpoint_reconstruction_loss": rec_loss.detach(),
            "policy_tension_clamp_loss": tension_loss.detach(),
            "value_support_release_loss": release_loss.detach(),
            "schedule_only_anti_certificate_loss": anti_loss.detach(),
            "mean_bridge_tension": out["tension"].mean().detach(),
            "mean_cert_strength": out["gate"].sum(dim=1).mean().detach(),
        }
```

---

## 4. 实验切入点

1. **Policy shift 构造**
   - `routine-to-alarm shift`：训练为固定查房，测试为告警后密集复测。
   - `panel-pack/split shift`：训练中变量同步联测，测试中异步拆分。
   - `valid-step padding shift`：改变序列有效长度与 padding 几何，测试 MASCIT 式 mask geometry shortcut。
   - `delayed-return shift`：question time 与 value arrival time 分离，测试 forward-only 模型是否提前写入风险。
   - `endpoint-preserving schedule edit`：保持左右端点值不变，只改变中间观测日历，测试 bridge certificate 是否被纯 policy 强化。

2. **对比方法**
   - TIDES / Mamba / ALPHABET 风格 interval-aware SSM。
   - HeteroNet 风格 observation / transition / profile token machine。
   - OPERA observation-process residual adapter。
   - NBSF cross-variable belief filtering。
   - Measurement-Triggered Channel Memories。
   - 历史方案：Do-TaintLedger、Do-AnswerLock、Do-GainLicense 以及更早的 DHN、CGS、PQD、PIIES、PLSM、ST-FDN、DPRWF 等。

3. **核心指标**
   - in-policy AUROC / AUPRC / macro-F1。
   - worst-policy accuracy / AUPRC。
   - reciprocal bridge tension under shift。
   - schedule-only certificate inflation：纯采样编辑是否增加可分类证据。
   - policy descriptor explainability：bridge gate 是否能被 OPERA-style descriptor 预测。
   - endpoint reconstruction gain：证据增强是否伴随 value endpoint 预测改善。

4. **消融实验**
   - 去掉 backward smoother，只保留 forward filter。
   - 去掉 physical `Delta` transport，改为 learned pseudo-step gate。
   - 去掉 `L_policy_tension_clamp`，检查 alarm burst / panel pack 是否重新强化 certificate。
   - 去掉 endpoint reconstruction，检查 bridge gate 是否退化为 attention gate。
   - 用普通 logits consistency 替代 certificate clamp，验证机制不是多视图一致性带来的。

---

## 5. 预期创新性

1. **从前向事件建模转向互惠时间桥**：不是问某个事件能否更新状态，而是问 forward filter 与 backward smoother 能否在真实物理时间与 value endpoints 上互相支持。
2. **从 observation descriptor residual 转向 descriptor anti-certificate**：吸收 OPERA 的观测过程显式量化，但只用它审计 bridge gate，绝不让 descriptor 直接修正风险 logit。
3. **从 cross-variable gain licensing 转向 bridge segment certification**：不为单条 source-target 同化边发证，而为一段病程桥的双向解释性发证。
4. **从 TIDES 物理时间传播到 sampling-policy robustness**：保留真实 `Delta` 作为传播步长，同时用反事实 schedule-only edits 检查 `Delta` 分布是否被当成类别捷径。
5. **与采样解耦框架低侵入兼容**：counterfactual intervention 只需区分 schedule-only edits 与 value-supported edits，就能训练 bridge clamp，而无需危险率、density ratio、conformal set、privacy noise、typed ledger 或 question-answer lock。

## 6. 一句话投稿卖点

**DRBC 首次把非规则采样时间序列分类中的 sampling-policy shift 表述为“前向过滤与后向平滑之间的病程桥互惠性被观测日历伪造”的问题，通过 TIDES-style 物理时间双向 belief encoder、reciprocal bridge tension 与 schedule-only anti-certificate loss，让分类器只读取由真实 value endpoints 双向支撑的 bridge certificate，而不是读取 alarm burst、panel pack、valid-step 或 observation-process descriptor 制造的单向采样捷径。**
