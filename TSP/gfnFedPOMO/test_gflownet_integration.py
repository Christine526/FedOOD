import torch
import numpy as np
import argparse
import os
from TSPModel import TSPModel
from TSPTrainer import TSPTrainer
from TSPGFlowNetEnv import TSPGFlowNetEnv
from TSPEnvAdapter import TSPEnvAdapter
from TSProblemDef import get_random_problems

def test_gflownet_integration(use_cuda=True, cuda_device_num=0):
    # 1. 设置测试参数
    problem_size = 5
    batch_size = 2
    pomo_size = 3
    
    # 检查CUDA是否可用并设置默认设备
    use_cuda = use_cuda and torch.cuda.is_available()
    if use_cuda:
        print(f"\nCUDA is available and will use device {cuda_device_num}")
        torch.cuda.set_device(cuda_device_num)  # 显式设置使用指定的GPU
        device = torch.device(f'cuda:{cuda_device_num}')
    else:
        print("\nCUDA is not available or not enabled, using CPU")
        device = torch.device('cpu')
    
    # 2. 初始化模型参数
    model_params = {
        'embedding_dim': 128,
        'encoder_layer_num': 6,
        'head_num': 8,
        'qkv_dim': 16,
        'sqrt_embedding_dim': 128 ** 0.5,
        'logit_clipping': 10,
        'ff_hidden_dim': 512,
        'problem_size': problem_size,
        'use_gflownet': True
    }
    
    # 3. 初始化环境参数
    env_params = {
        'problem_size': problem_size,
        'pomo_size': pomo_size,
        'device': device  # 传递设备信息给环境
    }
    
    # 4. 初始化优化器参数
    optimizer_params = {
        'optimizer': {
            'lr': 1e-4,
            'weight_decay': 1e-6
        },
        'scheduler': {
            'milestones': [200, 400],
            'gamma': 0.1
        }
    }
    
    # 5. 初始化训练器参数
    trainer_params = {
        'use_cuda': use_cuda,
        'cuda_device_num': cuda_device_num,  # 使用指定的CUDA设备号
        'epochs': 1,
        'train_episodes': 10,
        'train_batch_size': batch_size,
        'logging': {
            'model_save_interval': 1
        },
        'model_load': {
            'enable': False
        }
    }
    
    # 6. 创建模型和训练器
    print(f"\n=== 使用设备: {device} ===")
    
    model = TSPModel(**model_params).to(device)
    trainer = TSPTrainer(env_params, model_params, optimizer_params, trainer_params, client_num=1)
    
    # 7. 测试前向策略
    print("\n=== 测试前向策略 ===")
    problems = get_random_problems(batch_size, problem_size).to(device)
    env = TSPGFlowNetEnv(problem_size=problem_size, pomo_size=pomo_size, device=device)
    adapter = TSPEnvAdapter(env)
    adapter.load_problems(batch_size=batch_size)
    reset_state, _, _ = adapter.reset()
    
    # 获取初始step状态
    step_state, _, _ = adapter.pre_step()
    
    # 测试初始状态的前向策略
    model.pre_forward(reset_state)
    logits = model.get_forward_logits(step_state)
    print(f"初始状态前向策略logits形状: {logits.shape}")
    print(f"初始状态前向策略logits值: {logits}")   
    print(f"初始状态前向策略logits值范围: [{logits.min().item():.4f}, {logits.max().item():.4f}]")
    
    # 8. 测试后向策略
    print("\n=== 测试后向策略 ===")
    # 执行一步前向动作
    selected, _ = model(step_state)
    next_state, reward, done = adapter.step(selected)
    
    # 测试后向策略
    backward_logits = model.get_backward_logits(step_state, selected)
    if backward_logits is not None:
        print(f"后向策略logits形状: {backward_logits.shape}")
        print(f"后向策略logits值: {backward_logits}")
        print(f"后向策略logits值范围: [{backward_logits.min().item():.4f}, {backward_logits.max().item():.4f}]")
    
    # 9. 测试轨迹平衡损失
    print("\n=== 测试单个批次 ===")
    # 执行一个完整的训练批次
    batch_avg_length, batch_min_lengths, loss = trainer._train_one_batch(batch_size)
    print(f"测试批次平均路径长度: {batch_avg_length:.4f}")
    print(f"测试批次最短路径长度: {batch_min_lengths.min().item():.4f}")
    print(f"测试批次损失: {loss:.4f}")
    
    # 10. 验证奖励和分数计算
    print("\n=== 验证奖励和分数计算 ===")
    # 生成一个完整的路径进行验证
    adapter.reset()
    for _ in range(problem_size):
        # 选择下一个城市
        selected = torch.randint(0, problem_size, (batch_size, pomo_size), device=device)
        next_state, reward, done = adapter.step(selected)
        if done:
            break
            
    # 获取最终状态的距离和奖励
    distances = adapter._get_travel_distance()
    print(f"验证阶段路径距离形状: {distances.shape}")
    print(f"验证阶段路径距离范围: [{distances.min().item():.4f}, {distances.max().item():.4f}]")
    print(f"验证阶段平均路径长度: {distances.mean().item():.4f}")
    
    # GFlowNet环境的奖励计算
    gfn_rewards = env.convert_tsp_reward(distances)
    print(f"验证阶段GFlowNet奖励形状: {gfn_rewards.shape}")
    print(f"验证阶段GFlowNet奖励范围: [{gfn_rewards.min().item():.4f}, {gfn_rewards.max().item():.4f}]")
    print(f"验证阶段平均奖励: {gfn_rewards.mean().item():.4f}")
    
    # 11. 验证模型参数
    print("\n=== 验证模型参数 ===")
    print(f"logZ参数值: {model.logZ.item():.4f}")
    print(f"前向策略参数数量: {sum(p.numel() for p in model.decoder.parameters())}")
    print(f"后向策略参数数量: {sum(p.numel() for p in model.backward_decoder.parameters())}")
    
    # 12. 开始正式训练
    print("\n=== 开始正式训练 ===")
    trainer.run()
    print("\n训练完成，检查模型状态:")
    print(f"模型训练状态: {model.training}")
    print(f"优化器学习率: {trainer.optimizer.param_groups[0]['lr']:.6f}")
    
    # 13. 验证模型保存
    print("\n=== 验证模型保存 ===")
    ckpt_prefix = f"{trainer.result_folder}/client_1"
    best_model_path = f"{ckpt_prefix}/best_model-1.pt"
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path)
        print(f"最佳模型保存成功，平均路径长度: {checkpoint['best_avg_length']:.4f}")
    else:
        print("警告：最佳模型未保存")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='测试GFlowNet集成')
    parser.add_argument('--no-cuda', action='store_true', help='禁用GPU进行测试')
    parser.add_argument('--cuda-device', type=int, default=1, help='指定使用的CUDA设备号（默认：1）')
    args = parser.parse_args()
    
    # 除非明确指定--no-cuda，否则默认使用CUDA
    use_cuda = not args.no_cuda
    test_gflownet_integration(use_cuda=use_cuda, cuda_device_num=args.cuda_device) 