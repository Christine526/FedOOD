import torch
from gfn.gflownet import TBGFlowNet
from gfn.modules import DiscretePolicyEstimator, ScalarEstimator 
from gfn.samplers import Sampler
from gfn.utils.modules import MLP
from TSPGFlowNetEnv import TSPGFlowNetEnv
import torch.nn as nn

# 测试参数
problem_size = 20
batch_size = 4
pomo_size = 20
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # 使用第一个可用的CUDA显卡

def test_tsp_gflownet_env():
    print("== 测试TSPGFlowNetEnv环境 ==")
    
    # 1. 测试创建环境
    print("1. 创建环境...")
    # 测试不同分布类型
    distributions = ['uniform', 'gaussian', 'cluster']
    for dist in distributions:
        env = TSPGFlowNetEnv(
            problem_size=problem_size,
            pomo_size=pomo_size,
            distribution=dist,
            batch_size=batch_size,
            device=device
        )
        print(f"   - {dist}分布环境创建成功，城市坐标形状: {env.city_coords.shape}")
    
    # 使用统一分布进行后续测试
    env = TSPGFlowNetEnv(
        problem_size=problem_size,
        pomo_size=pomo_size,
        distribution='uniform',
        batch_size=batch_size,
        device=device
    )
    
    # 2. 测试状态重置
    print("\n2. 测试状态重置...")
    # 将batch_size作为元组传入
    states = env.reset(batch_shape=(batch_size,))
    print(f"   - 重置状态形状: {states.tensor.shape}")
    print(f"   - 前向掩码形状: {states.forward_masks.shape}")
    print(f"   - 后向掩码形状: {states.backward_masks.shape}")
    
    # 3. 测试动作选择和步骤执行
    print("\n3. 测试动作选择和步骤执行...")
    # 获取有效动作
    valid_actions = states.forward_masks.nonzero(as_tuple=True)[1]
    if len(valid_actions) > 0:
        # 确保我们有足够的有效动作
        valid_actions = valid_actions.reshape(batch_size, -1)[:, 0]
        actions = env.actions_from_tensor(valid_actions.unsqueeze(-1))
        
        # 执行一步
        new_states = env._step(states, actions)
        print(f"   - 执行一步后状态形状: {new_states.tensor.shape}")
        print(f"   - 初始状态[0]: {states.tensor[0]}")
        print(f"   - 选择动作[0]: {actions.tensor[0].item()}")
        print(f"   - 新状态[0]: {new_states.tensor[0]}")
    else:
        print("   - 没有找到有效的动作")
    
    # 4. 测试后向步骤
    print("\n4. 测试后向步骤...")
    # 选择一个有效的后向动作
    if new_states.backward_masks.any():
        back_valid_actions = new_states.backward_masks.nonzero(as_tuple=True)[1]
        if len(back_valid_actions) > 0:
            back_valid_actions = back_valid_actions.reshape(batch_size, -1)[:, 0]
            back_actions = env.actions_from_tensor(back_valid_actions.unsqueeze(-1))
            prev_states = env._backward_step(new_states, back_actions)
            print(f"   - 后向步骤成功，回到状态: {prev_states.tensor[0]}")
        else:
            print("   - 没有找到有效的后向动作")
    else:
        print("   - 当前状态没有有效的后向动作")
    
    # 5. 测试奖励计算
    print("\n5. 测试奖励计算...")
    # 创建一些完整路径（终止状态）
    terminal_states_tensor = torch.stack([torch.randperm(problem_size, device=device) 
                                         for _ in range(batch_size)])
    terminal_states = env.states_from_tensor(terminal_states_tensor)
    rewards = env.reward(terminal_states)
    log_rewards = env.log_reward(terminal_states)
    print(f"   - 终止状态奖励: {rewards}")
    print(f"   - 终止状态对数奖励: {log_rewards}")
    
    return env

def setup_gflownet(env):
    """设置GFlowNet及其相关组件"""
    print("\n== 设置GFlowNet组件 ==")
    
    # 创建状态编码器（预处理器）
    class TSPPreprocessor:
        def __init__(self, problem_size):
            self.problem_size = problem_size
            self.output_dim = problem_size * (problem_size + 1) + 2  # 增加特征维度
            
        def __call__(self, states):
            """将TSP路径状态编码为特征向量，增加更多特征"""
            batch_size = states.tensor.shape[0]
            device = states.tensor.device
            
            # 创建特征张量
            features = torch.zeros((batch_size, self.output_dim), device=device)
            
            # 对每个状态进行编码
            for i in range(batch_size):
                # 1. 基本的one-hot编码
                for pos, city in enumerate(states.tensor[i]):
                    if city >= 0:  # 如果有城市在这个位置
                        idx = pos * self.problem_size + city
                        features[i, idx] = 1.0
                
                # 2. 添加已访问城市数量的特征
                visited_count = (states.tensor[i] >= 0).sum()
                features[i, -2] = visited_count / self.problem_size
                
                # 3. 添加是否接近完成的特征
                features[i, -1] = 1.0 if visited_count >= self.problem_size - 1 else 0.0
            
            return features
    
    preprocessor = TSPPreprocessor(env.problem_size)
    
    # 创建改进的策略网络
    pf_module = MLP(
        input_dim=preprocessor.output_dim,
        output_dim=env.n_actions,
        hidden_dim=256,
        n_hidden_layers=2,
        activation_fn="relu"
    ).to(device)
    
    # 初始化网络参数
    def init_weights(m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)

    pf_module.apply(init_weights)
    
    # 创建后向策略网络（共享主干网络参数）
    pb_module = MLP(
        input_dim=preprocessor.output_dim,
        output_dim=env.n_actions-1,  # 后向策略不需要exit动作
        hidden_dim=256,
        n_hidden_layers=2,
        activation_fn="relu",
        trunk=pf_module.trunk  # 共享主干网络
    ).to(device)
    
    pb_module.apply(init_weights)
    
    # 创建改进的策略估计器
    class ImprovedPolicyEstimator(DiscretePolicyEstimator):
        def __init__(self, module, n_actions, is_backward=False, preprocessor=None, temperature=1.0):
            super().__init__(module, n_actions, is_backward, preprocessor)
            self.temperature = temperature
            self.exploration_prob = 0.1  # 探索概率
        
        def to_probability_distribution(self, states):
            logits = self.module(self.preprocess(states)) / self.temperature
            
            # 获取有效动作掩码
            if self.is_backward:
                valid_mask = states.backward_masks
            else:
                valid_mask = states.forward_masks
            
            # 应用掩码
            logits = torch.where(valid_mask, logits, torch.tensor(-1e9, device=logits.device))
            
            # 添加探索噪声
            if self.training and torch.rand(1).item() < self.exploration_prob:
                noise = torch.randn_like(logits) * 0.1
                logits = logits + noise
            
            # 数值稳定性处理
            max_logits = torch.max(logits, dim=-1, keepdim=True)[0]
            logits = logits - max_logits
            logits = torch.clamp(logits, min=-100, max=100)
            
            return torch.distributions.Categorical(logits=logits)

    # 创建策略估计器
    pf_estimator = ImprovedPolicyEstimator(
        pf_module, 
        n_actions=env.n_actions, 
        is_backward=False, 
        preprocessor=preprocessor,
        temperature=0.5  # 降低温度使分布更加尖锐
    )

    pb_estimator = ImprovedPolicyEstimator(
        pb_module, 
        n_actions=env.n_actions, 
        is_backward=True, 
        preprocessor=preprocessor,
        temperature=0.5
    )
    
    # 创建log-Z估计器
    class LogZModule(nn.Module):
        def __init__(self, hidden_dim=16):
            super().__init__()
            self.input_dim = 1
            self.output_dim = 1
            self.net = nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
            # 初始化参数
            self.apply(init_weights)
            
        def forward(self, x):
            if x is None:
                x = torch.ones(1, device=self.net[0].weight.device)
            elif not isinstance(x, torch.Tensor):
                x = torch.tensor([x], dtype=torch.float, device=self.net[0].weight.device)
            elif x.dim() == 0:
                x = x.unsqueeze(0)
            
            if x.dim() == 1:
                x = x.unsqueeze(-1)
            
            return self.net(x).squeeze(-1)

    # 创建一个自定义的ScalarEstimator子类
    class CustomScalarEstimator(ScalarEstimator):
        def __init__(self, module):
            super().__init__(module)
            
        def squeeze(self, *args, **kwargs):
            """实现 squeeze 方法，直接返回前向传播的结果"""
            x = torch.ones(1, device=self.module.net[0].weight.device)
            return self.forward(x)

    # 使用自定义的LogZModule
    logz_module = LogZModule(hidden_dim=16).to(device)

    # 使用自定义的ScalarEstimator
    logz_estimator = CustomScalarEstimator(logz_module)
    
    # 创建GFlowNet
    gflownet = TBGFlowNet(
        pf=pf_estimator,
        pb=pb_estimator,
        logZ=logz_estimator
    ).to(device)
    
    # 创建采样器
    sampler = Sampler(estimator=pf_estimator)
    
    # 创建优化器
    optimizer = torch.optim.Adam([
        {'params': gflownet.pf_pb_parameters(), 'lr': 1e-4},
        {'params': gflownet.logz_parameters(), 'lr': 1e-2}
    ])
    
    print("   - 前向策略网络创建成功")
    print("   - 后向策略网络创建成功")
    print("   - TBGFlowNet创建成功")
    print("   - 采样器创建成功")
    print("   - 优化器创建成功")
    
    return gflownet, sampler, optimizer

def test_gflownet_training():
    """测试GFlowNet训练过程"""
    print("\n=== 测试GFlowNet训练过程 ===")
    
    # 初始化环境和训练器
    env = TSPGFlowNetEnv(
        num_nodes=20,
        batch_size=5,
        pomo_size=4,
        device=torch.device('cpu')
    )
    trainer = TSPTrainer(env)
    
    print("\n1. 开始训练循环")
    for epoch in range(2):
        print(f"\n第 {epoch + 1} 轮训练")
        
        # 训练阶段
        for batch_idx in range(3):
            print(f"\n批次 {batch_idx + 1}")
            
            # 获取一个批次的训练数据
            batch = trainer._get_batch()
            if batch is None:
                print("   - 警告：获取批次失败")
                continue
                
            # 训练一个批次
            lengths, rewards, loss = trainer._train_one_batch(batch)
            
            # 检查rewards是否有效
            if rewards is None or rewards.numel() == 0:
                print("   - 警告：rewards为空，跳过此次迭代")
                continue
                
            print(f"   - Rewards形状: {rewards.shape}")
            print(f"   - Rewards值: {rewards}")
            print(f"   - 平均路径长度: {lengths.mean().item():.4f}")
            print(f"   - 损失: {loss.item():.4f}")
            
        # 评估阶段
        print("\n评估阶段")
        with torch.no_grad():
            batch = trainer._get_batch()
            if batch is not None:
                terminating_states = trainer.env.run_episodes()
                if terminating_states is not None:
                    rewards = trainer.env.reward(terminating_states)
                    if rewards is not None and rewards.numel() > 0:
                        print(f"   - 评估Rewards形状: {rewards.shape}")
                        print(f"   - 评估Rewards均值: {rewards.mean().item():.4f}")
                    else:
                        print("   - 警告：评估rewards为空或无效")
                else:
                    print("   - 警告：terminating_states为空")
            else:
                print("   - 警告：获取评估批次失败")
    
    print("\n测试完成")

def test_tsp_env_adapter():
    """测试TSPEnvAdapter类的功能"""
    print("\n== 测试TSPEnvAdapter适配器 ==")
    
    # 创建GFlowNet环境
    gfn_env = TSPGFlowNetEnv(
        problem_size=problem_size,
        pomo_size=pomo_size,
        distribution='uniform',
        batch_size=batch_size,
        device=device
    )
    
    # 创建适配器
    from TSPGFlowNetEnv import TSPEnvAdapter
    adapter = TSPEnvAdapter(gfn_env)
    
    # 1. 测试load_problems
    print("1. 测试load_problems...")
    adapter.load_problems(batch_size=batch_size)
    print(f"   - 加载问题成功，形状: {adapter.problems.shape}")
    
    # 2. 测试reset
    print("\n2. 测试reset...")
    reset_state, _, _ = adapter.reset()
    print(f"   - Reset状态的问题形状: {reset_state.problems.shape}")
    print(f"   - Step状态的掩码形状: {adapter.step_state.ninf_mask.shape}")
    
    # 3. 测试pre_step
    print("\n3. 测试pre_step...")
    step_state, _, _ = adapter.pre_step()
    print(f"   - pre_step返回了有效的step_state")
    
    # 4. 测试step (选择第一个节点)
    print("\n4. 测试step...")
    # 创建初始选择 (在POMO策略中，每个起点都不同)
    first_nodes = torch.arange(pomo_size, device=device)
    first_nodes = first_nodes.repeat(batch_size, 1)  # [batch_size, pomo_size]
    step_state, _, done = adapter.step(first_nodes)
    print(f"   - 执行一步后selected_count: {adapter.selected_count}")
    print(f"   - 选择的节点列表形状: {adapter.selected_node_list.shape}")
    
    # 5. 测试完整路径模拟
    print("\n5. 测试完整路径模拟...")
    
    # 重置环境
    adapter.reset()
    
    # 模拟完整路径
    done = False
    while not done:
        # 排除已访问城市
        available_mask = (adapter.step_state.ninf_mask != float('-inf'))
        
        # 选择第一个可用城市作为下一步
        # 这里简化为贪婪策略，实际应用中可以使用更复杂的策略
        next_nodes = torch.zeros((batch_size, pomo_size), dtype=torch.long, device=device)
        for b in range(batch_size):
            for p in range(pomo_size):
                avail = available_mask[b, p].nonzero(as_tuple=True)[0]
                if len(avail) > 0:
                    next_nodes[b, p] = avail[0]
        
        # 执行步骤
        step_state, reward, done = adapter.step(next_nodes)
    
    print(f"   - 完成路径，获得奖励: {reward.shape}")
    print(f"   - 路径长度: {adapter.selected_node_list.shape[2]}")
    
    # 6. 验证适配器中的_get_travel_distance方法
    print("\n6. 测试_get_travel_distance...")
    distances = adapter._get_travel_distance()
    print(f"   - 计算的旅行距离形状: {distances.shape}")
    
    return adapter

if __name__ == "__main__":
    # 先测试TSPGFlowNetEnv环境
    env = test_tsp_gflownet_env()
    
    # 测试TSPEnvAdapter适配器
    adapter = test_tsp_env_adapter()
    
    # 设置GFlowNet组件并测试训练
    gflownet, sampler, optimizer = setup_gflownet(env)
    test_gflownet_training()