"""
每个客户端的分布形式均不同,不再限制last_trainer
对每个客户端都进行绘图
"""
##########################################################################################
# Machine Environment Config

DEBUG_MODE = False
USE_CUDA = not DEBUG_MODE
CUDA_DEVICE_NUM = 1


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

from plots_train_saved import *

##########################################################################################
# parameters not to change
device = torch.device(f"cuda:{CUDA_DEVICE_NUM}" if USE_CUDA else "cpu")

# parameters to change
num_clients = 3 # 更改num_clients时也需要更改client_env_params
num_rounds = 25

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

# GFlowNet specific parameters
gflownet_params = {
    'temperature': 0.5,       # Temperature for softmax sampling in policies 较高温度（>1.0）：使概率分布更加平滑，增加探索；较低温度（<1.0）：使概率分布更加尖锐，聚焦在高概率动作上
    'exploration_prob': 0.01,  # Probability of taking random exploration steps
    'best_boost': 3.0,        # Boost factor for the best solution in weighted loss 越高损失计算越关注好的解
    'weight_temp': 1.0,       # Temperature for calculating weights in weighted loss 越高损失计算越关注好的解
    'lr_logz': 1e-2,          # Learning rate for logZ parameter
}

optimizer_params = {
    'optimizer': {
        'lr': 1e-4,
        'weight_decay': 1e-6
    },
    'scheduler': {
        'milestones': [501,], #对于tsp20和tsp50是501，对于tsp100是3001。这里获取要改一下scheduler机制，因为在FedPOMO中应该在total_epochs = epochs × num_rounds = 501 时调整学习率，而不是单独的 epochs 计数达到 501
        'gamma': 0.1
    }
}

trainer_params = {
    'use_cuda': USE_CUDA,
    'cuda_device_num': CUDA_DEVICE_NUM,
    'epochs': 20,
    'train_episodes': 100*1000,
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
    # Initialize logZ parameter with small random value for stability
    with torch.no_grad():
        model.logZ.data = torch.tensor(np.log(model_params['problem_size']), device=device)
    return model


def fed_avg(models):
    """Modified FedAvg implementation to properly handle GFlowNet-specific parameters"""
    # Standard parameters averaging
    global_state_dict = {}
    
    # Get keys from the first model
    keys = models[0].state_dict().keys()
    
    for key in keys:
        # Stack and average parameters from all models
        stacked_params = torch.stack([model.state_dict()[key] for model in models], dim=0)
        
        # Special handling for logZ parameter - use geometric mean instead of arithmetic mean
        if key == 'logZ':
            # Convert logZ to normal scale, average, then convert back to log scale
            exp_logZ = torch.exp(stacked_params)
            avg_exp_logZ = torch.mean(exp_logZ, dim=0)
            global_state_dict[key] = torch.log(avg_exp_logZ)
        else:
            # Standard arithmetic mean for other parameters
            global_state_dict[key] = torch.mean(stacked_params, dim=0)
    
    global_model = Model(**model_params).to(device)
    global_model.load_state_dict(global_state_dict)
    
    return global_model


def federated_train(num_clients, global_model, env_params, model_params, optimizer_params, trainer_params, gflownet_params, num_rounds):
    client_models = [None for _ in range(num_clients)]  # 初始化客户端模型列表

    # 初始化每个客户端的优化器状态字典
    client_optimizer_states = {i: None for i in range(num_clients)}

    for round in range(num_rounds):
        logger = logging.getLogger('root')
        logger.info("=================== Communicate Round {} ========================".format(round+1))
        logger.info(f"Current global logZ value: {global_model.logZ.item():.4f}")
        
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
            # 将gflownet_params参数添加到trainer_params中
            for key, value in gflownet_params.items():
                local_trainer_params[key] = value
            
            # 添加当前通信轮次信息
            local_trainer_params['current_round'] = round + 1
            
            trainer = Trainer(env_params=client_env_params,
                              model_params=model_params,
                              optimizer_params=optimizer_params,
                              trainer_params=local_trainer_params,
                              client_num=i+1)
            
            trainer.logger.info(" *** Client{}:{} Start Training with GFlowNet *** ".format(i+1, client_env_params['distribution']))
                
            # global_model在外循环中更新，所以通信频率就是内循环结束，每个client_model训练完所设置的epochs次数
            # 每轮通信中client_model都接受来自global_model的模型字典更新
            trainer.model.load_state_dict(copy.deepcopy(global_model.state_dict())) 

            # 如果该客户端有保存的优化器状态，则加载它
            if client_optimizer_states[i]:
                trainer.optimizer.load_state_dict(client_optimizer_states[i])
            
            trainer.run()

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

        # 聚合模型参数
        global_model = fed_avg(client_models_objs)

        # 记录聚合后的logZ值
        logger.info(f"Global logZ after aggregation: {global_model.logZ.item():.4f}")

        # 每一轮通信都保存全局模型和其他结果
        save_global_model(global_model, trainer.result_folder, round)

    return global_model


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


##########################################################################################

if __name__ == "__main__":
    main()


