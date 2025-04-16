import torch
import numpy as np
from TSPGFlowNetEnv import TSPGFlowNetEnv
import matplotlib.pyplot as plt

def test_reward_calculation():
    """测试奖励计算的合理性
    
    验证点：
    1. 奖励值范围是否正确
    2. 相对差异是否合理反映
    3. 多起点策略下的奖励分布
    """
    print("\n=== 测试奖励计算 ===")
    
    # 创建一个小规模的测试环境
    problem_size = 5
    batch_size = 2
    pomo_size = 4
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 创建一个确定性的环境用于测试
    # 设置固定的城市坐标
    city_coords = torch.tensor([
        [0.0, 0.0],  # 城市0在原点
        [1.0, 0.0],  # 城市1
        [1.0, 1.0],  # 城市2
        [0.0, 1.0],  # 城市3
        [0.5, 0.5],  # 城市4在中心
    ], device=device).unsqueeze(0)  # 添加batch维度
    
    env = TSPGFlowNetEnv(
        problem_size=problem_size,
        pomo_size=pomo_size,
        city_coords=city_coords,
        batch_size=batch_size,
        device=device
    )
    
    # 创建不同质量的路径进行测试
    paths = [
        [0, 1, 2, 3, 4],  # 较好的路径
        [0, 2, 4, 1, 3],  # 一般的路径
        [0, 4, 1, 3, 2],  # 较差的路径
        [0, 3, 1, 4, 2],  # 最差的路径
    ]
    
    # 将路径转换为状态张量
    states_tensor = torch.tensor(paths, device=device).repeat(batch_size, 1)
    states = env.states_from_tensor(states_tensor)
    
    # 计算奖励
    rewards = env.reward(states)
    log_rewards = env.log_reward(states)
    
    print("\n1. 奖励值范围检查:")
    print(f"奖励范围: [{rewards.min().item():.4f}, {rewards.max().item():.4f}]")
    print(f"对数奖励范围: [{log_rewards.min().item():.4f}, {log_rewards.max().item():.4f}]")
    
    # 计算路径长度
    distances = env._get_travel_distance(states.tensor)
    print("\n2. 路径质量与奖励对应关系:")
    for i, path in enumerate(paths):
        print(f"路径 {path}:")
        print(f"  - 距离: {distances[0].item():.4f}")
        print(f"  - 奖励: {rewards[0].item():.4f}")
        print(f"  - 对数奖励: {log_rewards[0].item():.4f}")
    
    return env, rewards, log_rewards, distances

def test_state_transitions():
    """测试状态转换的正确性
    
    验证点：
    1. 状态更新是否正确
    2. 动作掩码是否正确
    3. 前向和后向转换的一致性
    """
    print("\n=== 测试状态转换 ===")
    
    # 创建小规模测试环境
    problem_size = 4
    batch_size = 2
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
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
    
    # 创建测试环境
    problem_size = 5
    batch_size = 2
    pomo_size = problem_size  # 使用所有城市作为起点
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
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
    
    # 为每个起点生成一个贪心解
    solutions = []
    distances = []
    rewards = []
    
    for start_city in range(problem_size):
        # 创建初始状态
        state = torch.full((problem_size,), fill_value=-1, dtype=torch.long, device=device)
        state[0] = start_city
        state = state.unsqueeze(0)  # 添加batch维度
        states = env.states_from_tensor(state)
        
        # 使用贪心策略构建路径
        current_city = start_city
        remaining_cities = set(range(problem_size)) - {start_city}
        
        for _ in range(problem_size - 1):
            next_city = min(
                remaining_cities,
                key=lambda x: torch.norm(city_coords[0, current_city] - city_coords[0, x])
            )
            pos = (states.tensor[0] == -1).nonzero(as_tuple=True)[0][0]
            states.tensor[0, pos] = next_city
            current_city = next_city
            remaining_cities.remove(next_city)
        
        # 记录解和对应的距离
        solutions.append(states.tensor[0].cpu().numpy())
        distances.append(env._get_travel_distance(states.tensor)[0].item())
        rewards.append(env.reward(states)[0].item())
    
    print("\n1. 不同起点的解:")
    for i, (solution, distance, reward) in enumerate(zip(solutions, distances, rewards)):
        print(f"\n起点 {i}:")
        print(f"路径: {solution}")
        print(f"距离: {distance:.4f}")
        print(f"奖励: {reward:.4f}")
    
    # 绘制解的可视化
    plt.figure(figsize=(15, 5))
    
    # 绘制城市位置
    plt.subplot(121)
    cities = city_coords[0].cpu().numpy()
    plt.scatter(cities[:, 0], cities[:, 1], c='red', s=100)
    for i, (x, y) in enumerate(cities):
        plt.annotate(f'City {i}', (x, y))
    
    # 绘制最佳解的路径
    best_solution_idx = np.argmin(distances)
    best_solution = solutions[best_solution_idx]
    for i in range(len(best_solution)):
        city1 = cities[best_solution[i]]
        city2 = cities[best_solution[(i + 1) % len(best_solution)]]
        plt.plot([city1[0], city2[0]], [city1[1], city2[1]], 'b-')
    
    plt.title(f'最佳路径 (起点: 城市 {best_solution[0]})')
    plt.grid(True)
    
    # 绘制奖励分布
    plt.subplot(122)
    plt.bar(range(len(rewards)), rewards)
    plt.title('不同起点的奖励分布')
    plt.xlabel('起点城市')
    plt.ylabel('奖励值')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('pomo_test_results.png')
    plt.close()
    
    print(f"\n2. 统计信息:")
    print(f"最短距离: {min(distances):.4f}")
    print(f"最长距离: {max(distances):.4f}")
    print(f"平均距离: {np.mean(distances):.4f}")
    print(f"距离标准差: {np.std(distances):.4f}")
    
    print(f"\n最高奖励: {max(rewards):.4f}")
    print(f"最低奖励: {min(rewards):.4f}")
    print(f"平均奖励: {np.mean(rewards):.4f}")
    print(f"奖励标准差: {np.std(rewards):.4f}")
    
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