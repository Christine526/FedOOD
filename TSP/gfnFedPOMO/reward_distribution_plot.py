# Re-import necessary modules after code execution state reset
import matplotlib
matplotlib.use('Agg')  # 使用Agg后端

import torch
import matplotlib.pyplot as plt
import numpy as np

# 构造一个 TSP 路径长度 reward 分布模拟
path_lengths = torch.tensor([
    10.0, 12.5, 15.0, 18.0, 20.0, 25.0, 30.0, 35.0, 40.0, 50.0, 60.0, 80.0, 100.0
])
negative_rewards = -path_lengths

# GFlowNet reward 转换函数
def convert_tsp_reward(reward: torch.Tensor) -> torch.Tensor:
    positive_distance = -reward
    min_distance = positive_distance.min()
    relative_distance = positive_distance / min_distance
    scaled_reward = 1.0 / (1.0 + torch.log(relative_distance))
    scaled_reward = torch.clamp(scaled_reward, min=0.1, max=1.0)
    return scaled_reward

scaled_rewards = convert_tsp_reward(negative_rewards)

# 构造 HyperGrid reward 热力图
x = np.linspace(-2, 2, 100)
y = np.linspace(-2, 2, 100)
xx, yy = np.meshgrid(x, y)
reward_grid = np.exp(-(xx**2 + yy**2)) + 0.01

# 可视化两个 reward landscape
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# TSP reward 曲线图
axes[0].plot(path_lengths.numpy(), scaled_rewards.numpy(), marker='o', color='blue')
axes[0].set_title("TSP Reward Mapping")
axes[0].set_xlabel("Path Length (shorter is better)")
axes[0].set_ylabel("GFlowNet Scaled Reward")
axes[0].invert_xaxis()
axes[0].grid(True)

# HyperGrid reward 热力图
im = axes[1].imshow(reward_grid, extent=(-2, 2, -2, 2), origin='lower', cmap='viridis')
axes[1].set_title("HyperGrid Reward Landscape")
axes[1].set_xlabel("X Dimension")
axes[1].set_ylabel("Y Dimension")
fig.colorbar(im, ax=axes[1], label="Reward")

plt.tight_layout()
plt.savefig('output.png')
plt.close()