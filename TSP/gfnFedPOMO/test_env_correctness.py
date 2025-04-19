import torch
import numpy as np
from TSPGFlowNetEnv import TSPGFlowNetEnv
import matplotlib.pyplot as plt

device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
# 创建一个小规模的测试环境
problem_size = 5
batch_size = 2
pomo_size = 4

def test_reward_calculation():
    """测试奖励计算的合理性
    
    验证点：
    1. 奖励值范围是否正确
    2. 相对差异是否合理反映
    3. 多起点策略下的奖励分布
    """
    print("\n=== Testing Reward Calculation ===")
    
    # 创建一个有明显最优解的问题实例
    # 使用不规则的城市分布，确保不同路径有明显的质量差异
    city_coords = torch.tensor([
        [0.0, 0.0],    # 城市0：原点
        [2.0, 0.0],    # 城市1：较远的右侧
        [2.0, 2.0],    # 城市2：右上角
        [0.0, 0.5],    # 城市3：靠近原点的上方
        [1.0, 0.2],    # 城市4：偏右下方
    ], device=device).unsqueeze(0)
    
    env = TSPGFlowNetEnv(
        problem_size=problem_size,
        pomo_size=pomo_size,
        city_coords=city_coords,
        batch_size=batch_size,
        device=device
    )
    
    # 修改：确保路径形状正确 [batch_size, pomo_size, problem_size]
    # 将独立的路径合并为一个batch中的多个pomo路径
    paths = [
        [0, 3, 4, 1, 2],  # 较好的路径
        [0, 1, 2, 3, 4],  # 一般的路径
        [0, 2, 1, 4, 3],  # 较差的路径
        [0, 2, 4, 1, 3],  # 最差的路径
    ]
    
    # 创建正确形状的状态张量 [1, 4, problem_size]
    states_tensor = torch.tensor(paths, device=device).unsqueeze(0)  # 添加batch维度
    states = env.states_from_tensor(states_tensor)
    
    # 计算奖励
    if states.tensor.dim() == 2:
        # 如果是2D张量，重塑为3D: [1, paths_count, problem_size]
        reshaped_tensor = states.tensor.unsqueeze(0)
        print(f"重塑states.tensor从{states.tensor.shape}到{reshaped_tensor.shape}")
        distances = env._get_travel_distance(reshaped_tensor)
    else:
        # 已经是3D张量
        distances = env._get_travel_distance(states.tensor)
    
    rewards = env.reward(states)  # 形状为 [1, 4]
    log_rewards = env.log_reward(states)
    
    print("\n1. Path Quality Analysis:")
    print(f"Reward range: [{rewards.min().item():.4f}, {rewards.max().item():.4f}]")
    print(f"Log reward range: [{log_rewards.min().item():.4f}, {log_rewards.max().item():.4f}]")
    
    # 计算路径长度
    distances_flat = distances.reshape(-1)
    rewards_flat = rewards.reshape(-1)
    log_rewards_flat = log_rewards.reshape(-1)
    
    print("\n2. Path Quality vs Rewards:")
    for i, path in enumerate(paths):
        print(f"\nPath {i + 1}:")
        print(f"  Route: {path}")
        print(f"  Distance: {distances_flat[i].item():.4f}")
        print(f"  Reward: {rewards_flat[i].item():.4f}")
        print(f"  Log Reward: {log_rewards_flat[i].item():.4f}")
    
    # 绘制解的可视化
    plt.figure(figsize=(15, 5))
    
    # 设置字体
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # 使用更通用的字体
    plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
    
    # 绘制城市位置和路径
    plt.subplot(121)
    cities = city_coords[0].cpu().numpy()
    plt.scatter(cities[:, 0], cities[:, 1], c='red', s=100)
    
    # 添加城市标签
    for i, (x, y) in enumerate(cities):
        plt.annotate(f'City {i}', (x, y))
    
    # 绘制最佳路径（距离最短的路径）
    best_path_idx = distances.argmin().item()
    best_path = paths[best_path_idx]
    
    # 使用不同颜色绘制所有路径
    colors = ['b-', 'g--', 'r:', 'm-.']
    for i, path in enumerate(paths):
        path_coords = cities[path]
        # 添加返回起点的连线
        path_coords = np.vstack([path_coords, path_coords[0]])
        plt.plot(path_coords[:, 0], path_coords[:, 1], colors[i], 
                label=f'Path {i+1} (D={distances_flat[i].item():.2f})')
    
    plt.title('City Locations and Paths')
    plt.legend()
    plt.grid(True)
    
    # 绘制奖励分布
    plt.subplot(122)
    rewards_display = rewards.squeeze()  # 移除batch维度
    plt.bar(range(len(rewards_display)), rewards_display.cpu().numpy())
    plt.title('Reward Distribution')
    plt.xlabel('Path Index')
    plt.ylabel('Reward Value')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('pomo_test_results.png')
    plt.close()
    
    print(f"传入距离形状: {distances.shape}")
    print(f"示例距离内容: {distances[0]}")  # 打印第一个批次的所有路径距离
    
    return env, rewards, log_rewards, distances

def test_state_transitions():
    """测试状态转换的正确性
    
    验证点：
    1. 状态更新是否正确
    2. 动作掩码是否正确
    3. 前向和后向转换的一致性
    """
    print("\n=== 测试状态转换 ===")
    
    env = TSPGFlowNetEnv(
        problem_size=problem_size,
        batch_size=batch_size,
        device=device
    )
    
    # 1. 测试初始状态
    states = env.reset(batch_shape=(batch_size,))
    print("\n1. 初始状态检查:")
    print(f"状态张量:\n{states.tensor if hasattr(states, 'tensor') else states._tensor if hasattr(states, '_tensor') else states.data}")
    print(f"前向掩码:\n{states.forward_masks}")
    print(f"后向掩码:\n{states.backward_masks}")
    
    # 2. 测试前向转换
    print("\n2. 前向转换测试:")
    actions_sequence = []
    states_sequence = [states]
    
    for step in range(problem_size):
        # 获取有效动作
        valid_actions = states.forward_masks.nonzero(as_tuple=True)[1]
        if len(valid_actions) > 0:
            # 选择第一个有效动作
            action = valid_actions[0]
            action_tensor = action.unsqueeze(0).unsqueeze(0).expand(batch_size, 1)
            actions = env.actions_from_tensor(action_tensor)
            actions_sequence.append(actions)
            
            # 执行动作
            new_states = env.step(states, actions)
            states = env.states_from_tensor(new_states)  # 重要：使用states_from_tensor更新状态
            states_sequence.append(states)
            
            print(f"\nStep {step + 1}:")
            print(f"选择动作: {action.item()}")
            print(f"新状态:\n{states.tensor if hasattr(states, 'tensor') else states._tensor if hasattr(states, '_tensor') else states.data}")
    
    # 3. 测试后向转换
    print("\n3. 后向转换测试:")
    for step in range(len(actions_sequence) - 1, -1, -1):
        current_states = states_sequence[step + 1]
        action = actions_sequence[step]
        
        # 执行后向步骤
        prev_states_tensor = env.backward_step(current_states, action)
        prev_states = env.states_from_tensor(prev_states_tensor)  # 重要：使用states_from_tensor更新状态
        
        print(f"\nBack Step {step + 1}:")
        print(f"当前状态:")
        print(current_states.tensor if hasattr(current_states, 'tensor') else current_states._tensor if hasattr(current_states, '_tensor') else current_states.data)
        print(f"后向动作: {action.tensor[0].item()}")
        print(f"前一状态:")
        print(prev_states.tensor if hasattr(prev_states, 'tensor') else prev_states._tensor if hasattr(prev_states, '_tensor') else prev_states.data)
        
        # 验证是否与记录的状态一致
        orig_states = states_sequence[step]
        orig_tensor = orig_states.tensor if hasattr(orig_states, 'tensor') else orig_states._tensor if hasattr(orig_states, '_tensor') else orig_states.data
        prev_tensor = prev_states.tensor if hasattr(prev_states, 'tensor') else prev_states._tensor if hasattr(prev_states, '_tensor') else prev_states.data
        is_consistent = torch.all(prev_tensor == orig_tensor)
        print(f"状态一致性检查: {'通过' if is_consistent else '失败'}")
    
    return env, states_sequence, actions_sequence

def test_pomo_strategy():
    """测试多起点策略的效果
    
    验证点：
    1. 不同起点的解的多样性
    2. 奖励分布的合理性
    3. 最优解的发现能力
    """
    print("\n=== 测试多起点策略 ===")
    
    # 创建一个有明显最优解的问题实例
    city_coords = torch.tensor([
        [0.0, 0.0],  # 城市0：原点
        [1.0, 0.0],  # 城市1：右
        [1.0, 1.0],  # 城市2：右上
        [0.0, 1.0],  # 城市3：上
        [0.5, 0.5],  # 城市4：中心
    ], device=device).unsqueeze(0)  # 添加batch维度
    
    env = TSPGFlowNetEnv(
        problem_size=problem_size,
        pomo_size=pomo_size,
        city_coords=city_coords,
        batch_size=batch_size,
        device=device
    )
    
    # 创建初始状态张量 [batch_size, pomo_size, problem_size]
    states_tensor = torch.full((batch_size, pomo_size, problem_size), 
                             fill_value=-1, 
                             dtype=torch.long, 
                             device=device)
    
    # 设置每个序列的起始城市
    for i in range(pomo_size):
        states_tensor[:, i, 0] = i
    
    # 将状态张量重塑为 [batch_size * pomo_size, problem_size]
    states = env.states_from_tensor(states_tensor.reshape(-1, problem_size))
    
    # 使用贪心策略构建所有路径
    for step in range(1, problem_size):
        # 获取当前位置的城市索引
        current_cities = states.tensor[:, step-1]
        
        # 为每个序列找到最近的未访问城市
        next_cities = torch.zeros_like(current_cities)
        for b in range(batch_size * pomo_size):
            visited = set(states.tensor[b, :step].cpu().numpy())
            current_city = current_cities[b].item()
            
            # 找到最近的未访问城市
            min_dist = float('inf')
            best_city = -1
            for city in range(problem_size):
                if city not in visited:
                    dist = torch.norm(city_coords[0, current_city] - city_coords[0, city])
                    if dist < min_dist:
                        min_dist = dist
                        best_city = city
            next_cities[b] = best_city
        
        # 更新状态
        states.tensor[:, step] = next_cities
    
    # 在test_pomo_strategy函数中调用_get_travel_distance前，重塑states.tensor
    # 将
    reshaped_tensor = states.tensor.view(batch_size, pomo_size, problem_size)
    distances = env._get_travel_distance(reshaped_tensor)  # [batch_size, pomo_size]
    rewards = env.reward(states)  # [batch_size * pomo_size]
    
    # 重塑结果为 [batch_size, pomo_size]
    distances = distances.view(batch_size, pomo_size)
    rewards = rewards.view(batch_size, pomo_size)
    solutions = states.tensor.view(batch_size, pomo_size, problem_size)
    
    print("\n1. 不同起点的解:")
    for i in range(pomo_size):
        print(f"\n起点 {i}:")
        print(f"路径: {solutions[0, i].cpu().numpy()}")
        print(f"距离: {distances[0, i].item():.4f}")
        print(f"奖励: {rewards[0, i].item():.4f}")
    
    # 绘制解的可视化
    plt.figure(figsize=(15, 5))
    
    # 绘制城市位置
    plt.subplot(121)
    cities = city_coords[0].cpu().numpy()
    plt.scatter(cities[:, 0], cities[:, 1], c='red', s=100)
    for i, (x, y) in enumerate(cities):
        plt.annotate(f'City {i}', (x, y))
    
    # 绘制最佳解的路径
    best_solution_idx = distances[0].argmin().item()
    best_solution = solutions[0, best_solution_idx].cpu().numpy()
    for i in range(len(best_solution)):
        city1 = cities[best_solution[i]]
        city2 = cities[best_solution[(i + 1) % len(best_solution)]]
        plt.plot([city1[0], city2[0]], [city1[1], city2[1]], 'b-')
    
    plt.title(f'Best Path (Starting from City {best_solution[0]})')
    plt.grid(True)
    
    # 绘制奖励分布
    plt.subplot(122)
    rewards_flat = rewards.reshape(-1)
    plt.bar(range(len(rewards_flat)), rewards_flat.cpu().numpy())
    plt.title('Reward Distribution Across Starting Points')
    plt.xlabel('Starting City')
    plt.ylabel('Reward Value')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('pomo_test_results.png')
    plt.close()
    
    print(f"\n2. 统计信息:")
    print(f"最短距离: {distances[0].min().item():.4f}")
    print(f"最长距离: {distances[0].max().item():.4f}")
    print(f"平均距离: {distances[0].mean().item():.4f}")
    print(f"距离标准差: {distances[0].std().item():.4f}")
    
    print(f"\n最高奖励: {rewards[0].max().item():.4f}")
    print(f"最低奖励: {rewards[0].min().item():.4f}")
    print(f"平均奖励: {rewards[0].mean().item():.4f}")
    print(f"奖励标准差: {rewards[0].std().item():.4f}")
    
    return env, solutions, distances, rewards

if __name__ == "__main__":
    # 运行所有测试
    print("开始环境正确性验证...")
    
    # 1. 测试奖励计算
    env1, rewards1, log_rewards1, distances1 = test_reward_calculation()
    
    # 2. 测试状态转换
    env2, states_sequence, actions_sequence = test_state_transitions()
    
    # 3. 测试多起点策略
    env3, solutions, distances, rewards = test_pomo_strategy()
    
    print("\n所有测试完成!") 