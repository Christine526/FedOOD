# FedPOMO Step-Wise Reward 机制改造：详细计划与技术规范

## 1. 引言与背景

本文档旨在详细阐述将 **FedPOMO** 项目的奖励机制从当前的"仅最终奖励"（only-final-reward）改造为"逐步奖励"（step-wise reward）的技术方案。FedPOMO 是一个结合了联邦学习（Federated Learning）和 POMO（Policy Optimization with Multiple Optima）强化学习算法的项目，用于解决旅行商问题（TSP）。

当前的 FedPOMO 仅在一条完整的 TSP 路径规划完成后，根据总路径长度给予一个稀疏的奖励信号。这种稀疏奖励机制可能导致学习效率低下和信用分配不明确。

**ATraDiff** 是一个旨在通过生成高质量的合成轨迹来增强在线强化学习数据效率的框架，其核心思想是利用扩散模型学习轨迹分布并生成虚拟经验。

本次改造的目标是将 FedPOMO 的奖励反馈变得更稠密，提升其自身性能，并为未来可能与 ATraDiff (或其他类似轨迹生成框架) 的集成奠定基础，因为这些框架生成的合成轨迹也更适合包含逐步奖励信息。

## 2. 核心概念（前备知识）

为了让执行代码修改的 AI 充分理解上下文，以下是关键的前备知识：

### 2.1 FedPOMO 简介

*   **POMO (Policy Optimization with Multiple Optima)**:
    *   一种强化学习方法，通过为每个问题实例维护多个（`pomo_size`个）并行的解码过程（或称为"解决方案的起点"）来探索解空间。
    *   它通常使用基于 Transformer 的注意力模型作为策略网络，同时为多个并行的解决方案（轨迹）计算动作概率。
    *   其损失函数通常基于 REINFORCE 算法思想，利用 rollout 得到的总奖励来更新策略。
*   **联邦学习 (Federated Learning) 框架**:
    *   FedPOMO 在多个客户端上进行训练，每个客户端可以拥有不同数据分布特征的 TSP 问题。
    *   全局模型参数通过联邦平均（FedAvg）算法进行聚合，然后分发给各个客户端进行下一轮本地训练。
    *   文件 `FedOOD/TSP/FedPOMO/main.py` 中的 `federated_train` 和 `fed_avg` 函数是联邦学习流程的核心。
*   **当前稀疏奖励机制**:
    *   在 `FedOOD/TSP/FedPOMO/TSPEnv.py` 的 `step()` 方法中，只有当一条完整的 TSP 路径（轨迹）完成后 (`done == True`)，环境才会返回一个基于总路径长度的负奖励。在中间的每一步，奖励值为 `None` 或不明确。
    *   这导致在 `FedOOD/TSP/FedPOMO/TSPTrainer.py` 的 `_train_one_batch()` 中，智能体只能根据最终结果来学习，难以判断中间步骤决策的好坏。

### 2.2 ATraDiff 简介 (概念层面)

*   **核心思想**: 利用强大的生成模型（如扩散模型）学习离线数据中的轨迹分布。
*   **轨迹生成**: 在线强化学习过程中，基于学习到的分布生成完整的、高质量的"虚拟"轨迹（包含状态、动作、奖励）。
*   **Replay Buffer 增强**: 将这些生成的虚拟轨迹加入到强化学习算法的 Replay Buffer 中，以扩充训练数据，缓解真实环境交互成本高或数据稀疏的问题，从而提升数据效率和学习性能。
*   **与逐步奖励的关联**: 如果 ATraDiff 生成的轨迹包含每一步的奖励信息，那么接收这些轨迹的强化学习框架（如改造后的 FedPOMO）将能更好地利用它们。

### 2.3 Step-Wise Reward 的意义

从稀疏奖励（仅最终奖励）转向稠密奖励（每一步都有即时奖励）的主要优势包括：

*   **更稠密的反馈**: 智能体在每一步都能获得关于其动作好坏的直接反馈，而不是等到整个任务结束后。
*   **改善信用分配**: 更容易将最终结果与导致该结果的一系列特定动作联系起来，解决"哪个动作是好的/坏的"问题。
*   **加速学习**: 稠密的奖励信号通常能更快地引导策略学习。
*   **提高稳定性**: 学习过程可能更加稳定，因为奖励信号的方差可能更小。

## 3. 改造目标详解

本次改造的核心目标是将 FedPOMO 的 TSP 环境和训练逻辑修改为支持并利用 step-wise reward。具体来说：

*   **环境层面 (`TSPEnv.py`)**: 每当智能体选择一个城市（执行一步动作），环境应立即返回一个与该步移动距离相关的即时奖励。
*   **训练器层面 (`TSPTrainer.py`)**: 训练逻辑需要调整，以收集每一步的即时奖励，并基于这些即时奖励计算每一步的 discounted return (Gt)。损失函数的计算也需要相应调整，以利用 step-wise 的 Gt 和每一步动作的对数概率。
*   **兼容性**: 改造应尽量保持 FedPOMO 原有的 On-Policy 框架结构（REINFORCE 类型）和联邦学习机制不变。
*   **接口友好性**: 改造后的奖励机制应为未来集成 ATraDiff 等合成轨迹生成框架提供便利。

## 4. 技术规范与实施计划

### 4.1 受影响的核心模块

1.  `FedOOD/TSP/FedPOMO/TSPEnv.py` (环境奖励逻辑)
2.  `FedOOD/TSP/FedPOMO/TSPTrainer.py` (训练逻辑，包括回报计算和损失函数应用)

### 4.2 保持不变的模块

1.  `FedOOD/TSP/FedPOMO/TSPModel.py` (策略网络模型结构)
2.  `FedOOD/TSP/TSProblemDef.py` (问题定义与数据生成)
3.  `FedOOD/TSP/FedPOMO/main.py` (联邦学习总体框架)

### 4.3 详细修改方案

**A. `TSPEnv.py` 修改：实现 Step-Wise 即时奖励**

*   **A1. 修改 `step(self, selected)` 方法：**
    *   **A1.1. 计算即时奖励 `current_step_reward`**:
        *   **非第一步 (`self.selected_count > 0`)**:
            *   获取上一个选择的节点 `prev_node` (从 `self.selected_node_list` 的末尾，在它被当前 `selected` 更新之前)。
            *   当前选择的节点为 `current_node = selected`。
            *   从 `self.problems` (形状 `(batch_size, problem_size, 2)`) 中，使用 `prev_node` 和 `current_node` 作为索引，获取它们的坐标。注意，`self.problems` 存储的是所有节点的坐标，`prev_node` 和 `current_node` 存储的是节点的索引。需要使用 `gather` 或类似的张量操作根据索引提取坐标。
            *   计算 `prev_node` 和 `current_node` 之间的欧氏距离 `distance`。确保在 `batch_size` 和 `pomo_size` 维度上并行计算。
            *   `current_step_reward = -distance` (张量形状 `(batch_size, pomo_size)`)。
        *   **第一步 (`self.selected_count == 0`)**:
            *   `current_step_reward = torch.zeros(batch_size, self.pomo_size, device=self.problems.device)`。
    *   **A1.2. 返回即时奖励**:
        *   无论 `done` 是否为 `True`，`step()` 方法都应返回计算出的 `current_step_reward` 作为 `reward`。
        *   移除原先在 `done is True` 时才计算 `reward = -self._get_travel_distance()` 的逻辑。
*   **A2. (可选)保留 `_get_travel_distance(self)` 方法**:
    *   此方法可用于评估或记录最终路径长度，但不再直接参与 `step()`` 中的奖励回报。

**B. `TSPTrainer.py` 修改：适配 Step-Wise 奖励的训练逻辑**

*   **B1. 修改 `_train_one_batch(self, batch_size)` 方法内的 POMO Rollout 循环 (`while not done:`)**:
    *   **B1.1. 初始化奖励收集器**: 在循环开始前，初始化一个张量用于存储每条 POMO 轨迹在每一步的即时奖励。例如：`step_rewards_trajectory = torch.zeros(batch_size, self.env.pomo_size, self.env.problem_size, device=self.model.device)` (假设最大步数等于 `problem_size`)。
    *   **B1.2. 收集即时奖励**: 在 `state, reward, done = self.env.step(selected)` 之后，将返回的 `reward` (即时奖励) 存储到 `step_rewards_trajectory` 的对应时间步。时间步索引可以使用 `self.env.selected_count - 1` (因为 `selected_count` 在 `step` 后更新)。
*   **B2. 计算 Step-Wise Discounted Returns (Gt) 在 Rollout 循环之后**:
    *   **B2.1. 获取完整的 `step_rewards_trajectory`**。
    *   **B2.2. 计算 Gt**: 从后向前遍历每个时间步 `t` (从 `self.env.problem_size - 1` 到 `0`)，计算 `Gt = rt + gamma * G(t+1)`。
        *   `G(last_step) = r(last_step)`。
        *   折扣因子 `gamma`: 鉴于 TSP 通常是无折扣的，且 POMO 原设计可能未显式使用，建议先使用 `gamma = 1.0`。
        *   最终得到一个 `step_wise_Gt` 张量，形状为 `(batch_size, self.env.pomo_size, self.env.problem_size)`。
*   **B3. 修改 Advantage 和 Loss 计算**:
    *   **B3.1. 获取 Step-Wise Log Probabilities**: `prob_list` (由 `self.model(state)` 返回的 `prob` 逐步 `torch.cat`而成，确保其第三维对应时间步) 已经是 step-wise 的选择概率。计算 `step_wise_log_prob = prob_list.log()`。其形状应为 `(batch_size, self.env.pomo_size, self.env.problem_size)`。
    *   **B3.2. 定义 Advantage**: `advantage_signal = step_wise_Gt`。
    *   **B3.3. 计算损失**:
        *   `loss_per_step = -advantage_signal * step_wise_log_prob`。
        *   总损失 `loss_sum_over_steps = loss_per_step.sum(dim=2)` (沿时间步求和，得到每条 POMO 轨迹的总损失)。
        *   `loss_mean = loss_sum_over_steps.mean()` (在 batch 和 pomo 维度上求平均)。
*   **B4. 修改 Score 计算**:
    *   **B4.1. 计算总回报**: 在 rollout 结束后，对 `step_rewards_trajectory` 按时间步（第三个维度）求和，得到每条 POMO 轨迹的总回报（即负的总路径长度）。结果张量 `total_rewards_from_steps` 形状 `(batch_size, self.env.pomo_size)`。
    *   **B4.2. 计算 `score_mean`**:
        *   `max_pomo_total_reward, _ = total_rewards_from_steps.max(dim=1)` (选取每个问题实例下，pomo 条轨迹中最好的总回报)。
        *   `score_mean = max_pomo_total_reward.float().mean()`。

## 5. 实施清单

1.  **[ ] `TSPEnv.py`**: 在 `step()` 方法中，实现逻辑以计算并返回每一步选择城市所产生的即时奖励（移动距离的负值）。确保第一步奖励为0。
    *   *细节*: 注意从 `self.problems` 中根据节点索引提取坐标，并正确处理 `batch_size` 和 `pomo_size` 维度。
2.  **[ ] `TSPEnv.py`**: 移除 `step()` 方法中仅在 `done==True` 时计算总奖励的旧逻辑。
3.  **[ ] `TSPTrainer.py`**: 在 `_train_one_batch()` 的 rollout 循环前，初始化用于存储 step-wise rewards 的张量，确保 device 正确。
4.  **[ ] `TSPTrainer.py`**: 在 rollout 循环内，收集每一步从 `env.step()` 返回的即时奖励，并按时间步存入上述张量。
5.  **[ ] `TSPTrainer.py`**: 在 rollout 循环后，根据收集到的 step-wise rewards 计算每一步的 discounted return (Gt)。确认 `gamma` 值 (建议为 1.0)。
6.  **[ ] `TSPTrainer.py`**: 获取 step-wise log probabilities (`prob_list.log()`)，确保 `prob_list` 的维度与时间步对应。
7.  **[ ] `TSPTrainer.py`**: 定义 step-wise advantage (直接使用 Gt)。
8.  **[ ] `TSPTrainer.py`**: 修改损失函数计算，使其为 `-Gt * log(π(at|st))` 在所有时间步上的总和，然后求平均。
9.  **[ ] `TSPTrainer.py`**: 修改 `score_mean` 的计算逻辑，使其基于累加的 step-wise rewards 来反映负的总路径长度。
10. **[ ] (Review)** 确认 `TSPModel.py`, `TSProblemDef.py`, `main.py` 不需要修改。
11. **[ ] (Consideration for `TSPTester.py`)**: 评估 `TSPTester.py` 是否也需要调整其奖励处理逻辑以正确计算测试指标。如果 `TSPTester.py` 中的 `_test_one_batch` 依赖 `env.step()` 返回的 `reward` 来计算最终分数 (`score` 和 `aug_score`)，那么它应该能自动适应新的 step-wise reward，因为它似乎只关心最终 `done` 时的 `reward` (在原代码中是累积奖励，修改后也应该是累积奖励，只是由环境内部隐式累积或由测试器显式累积)。主要确认的是 `TSPTester.py` 中的 `reward.reshape` 和后续的 `max` 操作是否仍然有意义。如果它在 `while not done:` 循环中收集 `reward`，则需要类似 `TSPTrainer` 的修改。如果它只取最终 `done` 时的 `reward`，那么需要确保 `TSPEnv.py` 在 `done` 时返回的是该 trajectory 的总 step-wise reward 之和，或者 `TSPTester` 自己累积。**最佳实践是让 `TSPTester.py` 也显式累积 `env.step()` 返回的即时奖励来计算总分。**

## 6. 对未来与 ATraDiff 集成的展望

本次对 FedPOMO 的 step-wise reward 改造，将使其能够更自然地消费由 ATraDiff (或类似框架) 生成的、包含每一步奖励信息的合成轨迹。当 ATraDiff 生成 `(s, a, r)` 序列时，其中的 `r`可以直接被改造后的 FedPOMO 用作训练信号，从而使得合成数据能更有效地指导策略学习。这将是结合生成模型与强化学习以提升数据效率和性能的关键一步。
