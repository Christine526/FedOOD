"""
每个客户端的分布形式均不同,不再限制last_trainer
对每个客户端都进行绘图
"""
##########################################################################################
# Machine Environment Config

DEBUG_MODE = False
USE_CUDA = not DEBUG_MODE
CUDA_DEVICE_NUM = 3


##########################################################################################
# Path Config

import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "..")  # for problem_def
sys.path.insert(0, "../..")  # for utils


##########################################################################################
# import

import torch
import copy
import logging
import numpy as np
from utils.utils import *

from TSPTrainer import TSPTrainer as Trainer
from TSPModel import TSPModel as Model
from TSPGFlowNetEnv import TSPGFlowNetEnv
from TSPEnvAdapter import TSPEnvAdapter

from plots_train_saved import *

##########################################################################################
# parameters not to change
device = torch.device(f"cuda:{CUDA_DEVICE_NUM}" if USE_CUDA else "cpu")

# parameters to change
num_clients = 3  # 更改num_clients时也需要更改client_env_params
num_rounds = 3

env_params = {
    'problem_size': 20,
    'pomo_size': 20,
}

model_params = {
    'embedding_dim': 128,
    'sqrt_embedding_dim': 128**(1/2),
    'encoder_layer_num': 6,
    'qkv_dim': 16,
    'head_num': 8,
    'logit_clipping': 10,
    'ff_hidden_dim': 512,
    'eval_type': 'argmax',
    'use_gflownet': True,  # Enable GFlowNet training
}

# GFlowNet specific parameters - 改进的参数设置
gflownet_params = {
    # 采样和探索参数
    'temperature': 1.0,        # 温度参数，控制采样的随机性，1.0表示标准softmax
    'exploration_prob': 0.15,  # 探索概率，增加随机探索的机会

    # 奖励函数参数
    'alpha': 3.0,              # 奖励缩放参数，控制奖励对路径长度的敏感度
    'base': 2.0,               # 奖励基数参数，控制奖励的衰减速率
    'reward_scaling': 10.0,    # 奖励缩放因子，用于调整奖励的数值范围

    # 损失函数参数
    'weight_temp': 0.5,        # 权重温度参数，控制轨迹权重的分布
    'best_boost': 2.0,         # 最佳路径的权重提升因子，适度增强最佳路径
    'length_weight': 0.1,      # 路径长度直接优化项的权重
    'logz_reg': 0.001,         # logZ正则化系数，防止logZ过大

    # 优化器参数
    'lr_logz': 1e-2,           # logZ参数的学习率，降低以提高稳定性
}

optimizer_params = {
    'optimizer': {
        'lr': 1e-3,  # 增加学习率
        'weight_decay': 1e-7  # 减少权重衰减（从1e-6到1e-7）
    },
    'scheduler': {
        'type': 'cosine',  # 使用余弦退火调度器替代多步骤调度器
        'T_max': 100,      # 一个完整周期的迭代次数（epochs * num_rounds / 5）
        'eta_min': 1e-5,   # 最小学习率
        'warmup_epochs': 5 # 预热阶段的轮次数
    }
}

trainer_params = {
    'use_cuda': USE_CUDA,
    'cuda_device_num': CUDA_DEVICE_NUM,
    'epochs': 10,
    'train_episodes': 6400,
    'train_batch_size': 64,
    'logging': {
        'model_save_interval': 10,
        'img_save_interval': 10,
    },
    'model_load': {
        'enable': False,  # enable loading pre-trained model
        #'path': './result/20231227_222700_train__tsp_n50',  # directory path of pre-trained model and log files saved.
        #'epoch': 10,  # epoch version of pre-trained model to load.
    }
}

logger_params = {
    'log_file': {
        'desc': 'train_gfn_tsp_n20',  # Updated to indicate GFlowNet training
        'filename': 'run_log'
    }
}

##########################################################################################

def initialize_gfn_model(model_params):
    """Initialize a model with GFlowNet parameters"""
    model = Model(**model_params).to(device)

    # 更合理地初始化模型权重
    for name, param in model.named_parameters():
        if 'weight' in name:
            if len(param.shape) >= 2:  # 对于二维或更高维的权重矩阵使用xavier初始化
                torch.nn.init.xavier_uniform_(param, gain=0.01)
            else:  # 对于一维的偏置使用正态分布初始化
                torch.nn.init.normal_(param, mean=0.0, std=0.01)
        elif 'bias' in name:
            torch.nn.init.zeros_(param)  # 偏置初始化为0

    # Initialize logZ parameter with more stable initial value
    with torch.no_grad():
        # 使用问题大小的对数作为logZ的初始值，通常是一个合理的估计
        model.logZ.data = torch.tensor(np.log(model_params['problem_size']), device=device)

    return model


def fed_avg(models, client_lengths=None):
    """改进的FedAvg实现，使用更稳定的聚合方法

    Args:
        models: 客户端模型列表
        client_lengths: 可选，客户端模型的路径长度列表，用于计算权重

    Returns:
        聚合后的全局模型
    """
    logger = logging.getLogger('root')

    # 获取模型的logZ值
    logZ_values = [model.logZ.item() for model in models]
    logger.info(f"Client logZ values: {logZ_values}")

    # 计算基于性能的权重
    if client_lengths is not None:
        # 如果提供了路径长度，使用路径长度的倒数作为权重
        # 路径越短，权重越大
        inverse_lengths = [1.0/length for length in client_lengths]
        total = sum(inverse_lengths)
        weights = [val/total for val in inverse_lengths]
        logger.info(f"Using weights based on path lengths: {weights}")
    else:
        # 否则使用logZ值的指数作为权重的依据
        # 在GFlowNet中，logZ应该接近于log(Z)，其中Z是分配函数
        # 较小的logZ通常对应较短的路径

        # 使用softmax函数计算权重，温度参数控制权重分布的平滑程度
        def softmax(x, temp=1.0):
            x = np.array(x)
            # 对于logZ，我们希望较小的值获得较大的权重
            x = -x  # 取负值，使较小的logZ获得较大的权重
            x = np.exp(x / temp)
            return x / np.sum(x)

        # 使用softmax计算权重，温度参数0.5使权重分布更加集中
        weights = softmax(logZ_values, temp=0.5)
        logger.info(f"Using weights based on logZ values: {weights}")

    # 加权平均参数
    global_state_dict = {}
    keys = models[0].state_dict().keys()

    for key in keys:
        # 特殊处理logZ参数 - 使用更稳定的方法
        if key == 'logZ':
            # 方法1: 使用加权几何平均
            # 在log空间中，几何平均对应于算术平均
            weighted_logZ = sum(w * model.state_dict()[key].item() for w, model in zip(weights, models))
            global_state_dict[key] = torch.tensor(weighted_logZ, device=device)

            # 记录聚合前后的logZ变化
            logger.info(f"Original logZ values: {[model.state_dict()[key].item() for model in models]}")
            logger.info(f"Aggregated logZ value: {weighted_logZ:.4f}")
        else:
            # 对其他参数使用加权平均
            # 使用更稳定的实现方式
            param_shape = models[0].state_dict()[key].shape
            if len(param_shape) == 0:  # 标量参数
                # 直接计算加权平均
                weighted_param = sum(w * model.state_dict()[key].item() for w, model in zip(weights, models))
                global_state_dict[key] = torch.tensor(weighted_param, device=device)
            else:
                # 张量参数 - 使用torch操作进行加权平均
                weighted_params = []
                for i, model in enumerate(models):
                    weighted_param = model.state_dict()[key] * weights[i]
                    weighted_params.append(weighted_param)
                global_state_dict[key] = torch.sum(torch.stack(weighted_params, dim=0), dim=0)

    # 创建新的全局模型并加载聚合后的参数
    global_model = Model(**model_params).to(device)
    global_model.load_state_dict(global_state_dict)

    return global_model


def federated_train(num_clients, global_model, env_params, model_params, optimizer_params, trainer_params, gflownet_params, num_rounds):
    client_models = [None for _ in range(num_clients)]  # 初始化客户端模型列表

    # 初始化每个客户端的优化器状态字典
    client_optimizer_states = {i: None for i in range(num_clients)}

    # 记录每个客户端的最佳性能
    client_best_lengths = {i: float('inf') for i in range(num_clients)}
    best_global_model = None
    best_global_length = float('inf')

    for round in range(num_rounds):
        logger = logging.getLogger('root')
        logger.info("=================== Communicate Round {} ========================".format(round+1))
        logger.info(f"Current global logZ value: {global_model.logZ.item():.4f}")

        round_client_lengths = []  # 跟踪这一轮各客户端的长度

        # 添加学习率衰减
        if round > 0:
            # 每轮通信后降低学习率，帮助稳定训练
            for i in range(num_clients):
                if client_optimizer_states[i]:
                    for param_group in client_optimizer_states[i]['param_groups']:
                        param_group['lr'] *= 0.9  # 每轮降低10%

        # 训练每个客户端模型
        for i in range(num_clients):
            # 根据客户端ID修改数据分布类型
            client_env_params = env_params.copy()
            if i == 0:
                client_env_params['distribution'] = 'gaussian'
            elif i == 1:
                client_env_params['distribution'] = 'cluster'
            else:
                client_env_params['distribution'] = 'uniform'

            # 创建新的 Trainer 实例，传入GFlowNet参数
            local_trainer_params = copy.deepcopy(trainer_params)

            # 添加轮次自适应参数
            round_factor = min(1.0 + round * 0.2, 3.0)  # 随着轮次增加，增强奖励对比度

            # 将gflownet_params参数添加到trainer_params中，并根据轮次调整
            for key, value in gflownet_params.items():
                if key == 'alpha':
                    # 随着轮次增加alpha，增强对短路径的偏好
                    local_trainer_params[key] = value * round_factor
                elif key == 'base':
                    # 随着轮次减小base，扩大奖励差异
                    local_trainer_params[key] = value / round_factor
                else:
                    local_trainer_params[key] = value

            # 添加当前通信轮次信息
            local_trainer_params['current_round'] = round + 1

            trainer = Trainer(env_params=client_env_params,
                              model_params=model_params,
                              optimizer_params=optimizer_params,
                              trainer_params=local_trainer_params,
                              gflownet_params=gflownet_params,
                              client_num=i+1)

            trainer.logger.info(" *** Client{}:{} Start Training with GFlowNet *** ".format(i+1, client_env_params['distribution']))

            # 在第一轮通信随机初始化模型参数，之后使用global_model
            if round == 0:
                # 第一轮随机初始化，提高探索性
                trainer.model = initialize_gfn_model(model_params)
            else:
                # 后续轮次使用global_model
                trainer.model.load_state_dict(copy.deepcopy(global_model.state_dict()))

            # 如果该客户端有保存的优化器状态，则加载它
            if client_optimizer_states[i]:
                trainer.optimizer.load_state_dict(client_optimizer_states[i])

            trainer.run()

            # 记录本轮客户端的性能
            current_length = trainer.get_best_model_length()
            round_client_lengths.append(current_length)
            logger.info(f"Client {i+1} best length in this round: {current_length:.4f}")

            # 更新客户端历史最佳记录
            if current_length < client_best_lengths[i]:
                client_best_lengths[i] = current_length
                logger.info(f"New best length for Client {i+1}: {current_length:.4f}")

                # 保存这个客户端的最佳模型
                client_best_model_path = os.path.join(trainer.result_folder, f'client_{i+1}_best_model.pt')
                torch.save({
                    'model_state_dict': trainer.model.state_dict(),
                    'length': current_length,
                    'round': round + 1,
                    'epoch': trainer.global_best_epoch  # 使用global_best_epoch替代best_model_epoch
                }, client_best_model_path)

            # 更新客户端模型状态字典
            # 注意client_models列表现在包含的是模型的状态字典（一个OrderedDict对象），而不是模型对象本身
            client_models[i] = copy.deepcopy(trainer.model.state_dict())
            client_optimizer_states[i] = trainer.optimizer.state_dict()

            # 记录本轮客户端的logZ值
            trainer.logger.info(f"Client {i+1} logZ after training: {trainer.model.logZ.item():.4f}")

        # 创建模型对象列表，用于聚合
        client_models_objs = [Model(**model_params).to(device) for _ in range(num_clients)]
        for model_obj, state_dict in zip(client_models_objs, client_models):
            model_obj.load_state_dict(state_dict)

        # 使用客户端长度进行加权聚合
        global_model = fed_avg(client_models_objs, client_lengths=round_client_lengths)

        # 记录聚合后的logZ值
        logger.info(f"Global logZ after aggregation: {global_model.logZ.item():.4f}")

        # 在每轮聚合后，确保logZ在合理范围内
        with torch.no_grad():
            # 限制logZ的范围在合理区间内
            problem_size = env_params['problem_size']
            min_logz = np.log(0.1)  # 下限
            max_logz = np.log(problem_size * 10.0)  # 上限

            current_logz = global_model.logZ.item()
            if current_logz < min_logz or current_logz > max_logz:
                clamped_logz = max(min_logz, min(max_logz, current_logz))
                global_model.logZ.copy_(torch.tensor(clamped_logz, device=device))
                logger.info(f"Global logZ clamped from {current_logz:.4f} to {clamped_logz:.4f}")

        # 评估全局模型性能并记录
        global_length = evaluate_global_model(global_model, env_params)
        logger.info(f"Global model length after aggregation: {global_length:.4f}")

        # 如果全局模型有改进，保存为最佳模型
        if global_length < best_global_length:
            best_global_length = global_length
            best_global_model = copy.deepcopy(global_model)
            logger.info(f"New best global model with length: {best_global_length:.4f}")

            # 保存最佳全局模型
            best_model_path = os.path.join(trainer.result_folder, 'best_global_model.pt')
            torch.save({
                'model_state_dict': best_global_model.state_dict(),
                'length': best_global_length,
                'round': round + 1
            }, best_model_path)

        # 记录当前轮次的平均性能
        avg_length = sum(round_client_lengths) / len(round_client_lengths)
        logger.info(f"Round {round+1} average length across clients: {avg_length:.4f}")

        # 每一轮通信都保存全局模型和其他结果
        save_global_model(global_model, trainer.result_folder, round)

    return best_global_model  # 返回最佳全局模型而不是最后一个


def save_global_model(model, save_path, round):
    """保存全局模型到指定路径，增加保存logZ值"""
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    # 修改文件名以包含round参数。由于round从0开始，所以加1。
    filename = f'globalModel-{round + 1}.pt'
    save_file_path = os.path.join(save_path, filename)

    # 保存模型状态字典和logZ值
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'logZ': model.logZ.item()
    }
    torch.save(checkpoint, save_file_path)

    # 额外保存当前logZ值到单独的文件，用于跟踪
    logz_file = os.path.join(save_path, 'logZ_values.txt')
    with open(logz_file, 'a') as f:
        f.write(f"Round {round + 1}: {model.logZ.item():.6f}\n")


def _set_debug_mode():
    global device, trainer_params, num_clients, num_rounds
    device = torch.device(f"cpu")
    trainer_params['epochs'] = 2
    trainer_params['train_episodes'] = 10
    trainer_params['train_batch_size'] = 4
    num_clients = 3
    num_rounds = 2



def _print_config():
    logger = logging.getLogger('root')
    logger.info('DEBUG_MODE: {}'.format(DEBUG_MODE))
    logger.info('USE_CUDA: {}, CUDA_DEVICE_NUM: {}'.format(USE_CUDA, CUDA_DEVICE_NUM))
    logger.info('num_clients: {}, num_rounds: {}'.format(num_clients, num_rounds))
    logger.info('GFlowNet Mode: {}'.format(model_params['use_gflownet']))
    if model_params['use_gflownet']:
        logger.info('GFlowNet Parameters: {}'.format(gflownet_params))
    [logger.info(g_key + "{}".format(globals()[g_key])) for g_key in globals().keys() if g_key.endswith('params')]

def plot_logz_values(logz_file, result_folder):
    """Plot the evolution of logZ values across communication rounds"""
    import matplotlib.pyplot as plt

    # Read logZ values
    rounds = []
    logz_values = []

    with open(logz_file, 'r') as f:
        for line in f:
            if line.strip():
                parts = line.strip().split(':')
                round_num = int(parts[0].split()[1])
                logz_value = float(parts[1].strip())
                rounds.append(round_num)
                logz_values.append(logz_value)

    # Create plot
    plt.figure(figsize=(10, 6))
    plt.plot(rounds, logz_values, 'b-o', linewidth=2)
    plt.xlabel('Communication Round')
    plt.ylabel('logZ Value')
    plt.title('Evolution of logZ Parameter')
    plt.grid(True)

    # Save figure
    plt.savefig(os.path.join(result_folder, 'logZ_evolution.png'))
    plt.close()


# 更新evaluate_global_model函数
def evaluate_global_model(model, env_params):
    """评估全局模型在TSP问题上的性能"""
    logger = logging.getLogger('root')
    logger.info("Evaluating global model performance...")

    num_problems=200
    test_batch_size=10

    # 添加分布类型，使用'mixed'作为检验全局模型的默认分布
    # Initialize GFlowNet environment
    test_env = TSPGFlowNetEnv(
        problem_size=env_params['problem_size'],
        pomo_size=env_params['pomo_size'],
        distribution=env_params.get('distribution', 'mixed'),
        batch_size=test_batch_size,
        device=device
    )

    # Create compatibility layer with original environment interface
    env = TSPEnvAdapter(test_env)

    # 评估函数实现
    total_length = 0.0
    batches = num_problems // test_batch_size

    with torch.no_grad():
        model.eval()
        for i in range(batches):
            remaining = min(test_batch_size, num_problems - i * test_batch_size)
            if remaining <= 0:
                break

            # 重置环境
            env.load_problems(remaining)
            reset_state, _, _ = env.reset()

            # 使用模型的预处理
            model.pre_forward(reset_state)

            # 初始状态
            state, reward, done = env.pre_step()

            # 使用模型进行推理
            while not done:
                # 获取模型输出的概率
                logits = model.get_forward_logits(state)

                # 使用argmax策略选择动作
                action = torch.argmax(logits, dim=2)

                # 执行动作
                state, reward, done = env.step(action)

            # 计算这个批次的平均路径长度
            distances = env._get_travel_distance()  # 直接获取实际距离
            batch_avg_length = distances.mean().item()

            # 累加长度
            total_length += batch_avg_length * remaining

    # 返回平均长度
    avg_length = total_length / num_problems
    model.train()

    logger.info(f"Global model evaluation: Average path length = {avg_length:.4f}")
    return avg_length


def main():
    if DEBUG_MODE:
        _set_debug_mode()

    create_logger(**logger_params)
    _print_config()

    # 初始化global_model，使用支持GFlowNet的初始化
    model_params['problem_size'] = env_params['problem_size']  # Ensure problem_size is set for logZ initialization
    global_model = initialize_gfn_model(model_params)

    # 调用联邦学习训练函数，增加GFlowNet参数
    global_model = federated_train(num_clients, global_model, env_params, model_params,
                                   optimizer_params, trainer_params, gflownet_params, num_rounds)

    # 绘制各个客户端训练的图像
    result_folder = get_result_folder()
    run_log_path = '{}/run_log'.format(result_folder)
    client_data = parse_log_data(run_log_path)
    plot_scores_and_losses(client_data, result_folder, num_rounds)

    # 绘制logZ变化图
    logz_file = os.path.join(result_folder, 'logZ_values.txt')
    if os.path.exists(logz_file):
        plot_logz_values(logz_file, result_folder)

    logger = logging.getLogger('root')
    logger.info("Plots are saved successfully.")


##########################################################################################

if __name__ == "__main__":
    main()


