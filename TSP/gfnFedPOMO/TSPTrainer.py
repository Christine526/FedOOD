import os
import torch
from logging import getLogger
import copy
import random
import numpy as np

from TSPGFlowNetEnv import TSPGFlowNetEnv
from TSPEnvAdapter import TSPEnvAdapter
from TSPModel import TSPModel as Model

from torch.optim import Adam as Optimizer
from torch.optim.lr_scheduler import MultiStepLR as Scheduler

import sys
sys.path.append("../../")  # Add parent directory to Python path
from utils.utils import *


class TSPTrainer:
    def __init__(self, #创建 TSPTrainer 类的实例时调用，用于初始化训练器的各个组件和参数。它会设置训练所需的环境参数、模型参数、优化器参数和训练参数等。还会初始化日志记录器、结果文件夹等，并根据是否使用 CUDA 进行相应的设备设置。
                 env_params,
                 model_params,
                 optimizer_params,
                 trainer_params,
                 gflownet_params,
                 client_num):

        # save arguments
        self.env_params = env_params
        self.model_params = model_params
        self.optimizer_params = optimizer_params
        self.trainer_params = trainer_params
        self.gflownet_params = gflownet_params
        # result folder, logger
        self.logger = getLogger(name='trainer')
        self.result_folder = get_result_folder()
        self.result_log = LogData()
        self.client_num = client_num

        # 初始化全局最佳模型记录
        self.global_best_avg_length = float('inf')
        self.global_best_epoch = None
        self.global_best_model_state = None

        # 获取当前通信轮次，如果在trainer_params中提供的话
        self.current_round = trainer_params.get('current_round', 1)

        # 检查是否有之前轮次的最佳模型，并加载其性能指标
        self.client_best_avg_length = float('inf')
        self.client_best_round = None
        self.client_best_epoch = None
        self.load_previous_best_model_info()

        # cuda
        USE_CUDA = self.trainer_params['use_cuda']
        if USE_CUDA:
            cuda_device_num = self.trainer_params['cuda_device_num']
            torch.cuda.set_device(cuda_device_num)
            device = torch.device('cuda', cuda_device_num)
            torch.set_default_tensor_type('torch.cuda.FloatTensor')
        else:
            device = torch.device('cpu')
            torch.set_default_tensor_type('torch.FloatTensor')

        # Main Components
        self.model = Model(**self.model_params)

        # 保存奖励函数参数
        self.alpha = self.gflownet_params.get('alpha', 3.0)  # 默认值3.0
        self.base = self.gflownet_params.get('base', 2.0)    # 默认值2.0

        # Initialize GFlowNet environment
        self.gfn_env = TSPGFlowNetEnv(
            problem_size=self.env_params['problem_size'],
            pomo_size=self.env_params['pomo_size'] if 'pomo_size' in self.env_params else None,
            distribution=self.env_params['distribution'],
            batch_size=self.trainer_params['train_batch_size'],
            device=device
        )

        # Create compatibility layer with original environment interface
        self.env = TSPEnvAdapter(self.gfn_env)

        # 将trainer引用传递给环境适配器，以便访问奖励函数参数
        self.env.set_trainer(self)

        self.logger.info(f"Using reward function parameters: alpha={self.alpha}, base={self.base}")

        # Create optimizer with separate learning rate for logZ parameter if specified
        if 'lr_logz' in self.gflownet_params:
            # Create parameter groups with different learning rates
            policy_params = [p for n, p in self.model.named_parameters() if n != 'logZ']
            logz_params = [p for n, p in self.model.named_parameters() if n == 'logZ']

            # Log the parameter groups
            self.logger.info(f"Using separate learning rate for logZ: {self.gflownet_params['lr_logz']}")
            self.logger.info(f"Policy parameters count: {sum(p.numel() for p in policy_params)}")
            self.logger.info(f"LogZ parameters count: {sum(p.numel() for p in logz_params)}")

            # Create optimizer with parameter groups
            self.optimizer = Optimizer([
                {'params': policy_params, **self.optimizer_params['optimizer']},
                {'params': logz_params, 'lr': self.gflownet_params['lr_logz']}
            ])
        else:
            # Standard optimizer for all parameters
            self.optimizer = Optimizer(self.model.parameters(), **self.optimizer_params['optimizer'])

        # 创建合适的学习率调度器
        if self.optimizer_params['scheduler']['type'] == 'cosine':
            from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts

            # 获取调度器参数
            T_max = self.optimizer_params['scheduler'].get('T_max', 100)
            eta_min = self.optimizer_params['scheduler'].get('eta_min', 1e-5)

            # 使用余弦退火调度器
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=T_max,
                eta_min=eta_min
            )

            self.logger.info(f"Using CosineAnnealingLR scheduler with T_max={T_max}, eta_min={eta_min}")
        else:
            # 默认使用多步骤调度器
            self.scheduler = Scheduler(self.optimizer, **self.optimizer_params['scheduler'])
            self.logger.info("Using MultiStepLR scheduler")

        # Restore
        self.start_epoch = 1
        model_load = trainer_params['model_load']
        if model_load['enable']:
            checkpoint_fullname = '{path}/checkpoint-{epoch}.pt'.format(**model_load)
            checkpoint = torch.load(checkpoint_fullname, map_location=device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.start_epoch = 1 + model_load['epoch']
            self.result_log.set_raw_data(checkpoint['result_log'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.last_epoch = model_load['epoch']-1
            self.logger.info('Saved Model Loaded !!')

        # utility
        self.time_estimator = TimeEstimator()

    def load_previous_best_model_info(self):
        """加载之前轮次的最佳模型信息，以便与当前轮次进行比较"""
        if self.current_round <= 1:
            # 第一轮通信，不需要加载
            return

        ckpt_prefix = '{}/client_{}'.format(self.result_folder, self.client_num)
        if not os.path.exists(ckpt_prefix):
            # 客户端目录不存在，可能是第一次运行
            return

        # 查找所有以best_model开头的文件
        best_model_files = []
        for file in os.listdir(ckpt_prefix):
            if file.startswith('best_model-'):
                best_model_files.append(file)

        if not best_model_files:
            # 没有找到best_model文件
            return

        # 获取所有模型文件的性能信息
        best_avg_length = float('inf')
        best_round = None
        best_epoch = None

        for file in best_model_files:
            try:
                # 从文件名解析信息 (best_model-{round}-{epoch}.pt)
                parts = file[:-3].split('-')  # 去掉.pt并分割
                if len(parts) >= 3:
                    round_num = int(parts[1])
                    epoch_num = int(parts[2])

                    # 尝试加载模型以获取性能指标
                    model_path = os.path.join(ckpt_prefix, file)
                    if os.path.exists(model_path):
                        model_data = torch.load(model_path, map_location='cpu')
                        if 'best_avg_length' in model_data:
                            avg_length = model_data['best_avg_length']

                            if avg_length < best_avg_length:
                                best_avg_length = avg_length
                                best_round = round_num
                                best_epoch = epoch_num
            except Exception as e:
                self.logger.info(f"Error loading previous model info from {file}: {str(e)}")
                continue

        if best_round is not None:
            self.client_best_avg_length = best_avg_length
            self.client_best_round = best_round
            self.client_best_epoch = best_epoch
            self.logger.info(f"Loaded previous best model info: round {best_round}, epoch {best_epoch}, avg_length {best_avg_length:.4f}")

    def run(self):
        self.time_estimator.reset(self.start_epoch)
        for epoch in range(self.start_epoch, self.trainer_params['epochs']+1):
            self.logger.info('=================================================================')

            # Train - 确保变量名与返回值匹配
            mean_length, epoch_best_avg_length, std_length, train_loss, best_avg_length = self._train_one_epoch(epoch)

            # LR Decay
            self.scheduler.step()

            # 记录所有指标
            self.result_log.append('train_mean_length', epoch, mean_length)
            self.result_log.append('train_best_avg_length', epoch, epoch_best_avg_length)
            self.result_log.append('train_std_length', epoch, std_length)
            self.result_log.append('train_loss', epoch, train_loss)

            ############################
            # Logs & Checkpoint
            ############################
            elapsed_time_str, remain_time_str = self.time_estimator.get_est_string(epoch, self.trainer_params['epochs'])
            self.logger.info("Epoch {:3d}/{:3d}: Time Est.: Elapsed[{}], Remain[{}]".format(
                epoch, self.trainer_params['epochs'], elapsed_time_str, remain_time_str))

            # Log current logZ value
            if hasattr(self.model, 'logZ'):
                self.logger.info(f"Current logZ value: {self.model.logZ.item():.4f}")

            all_done = (epoch == self.trainer_params['epochs'])
            model_save_interval = self.trainer_params['logging']['model_save_interval']

            if all_done or (epoch % model_save_interval) == 0:
                self.logger.info("Saving client_trained_model")
                checkpoint_dict = {
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'result_log': self.result_log.get_raw_data()
                }
                ckpt_prefix = '{}/client_{}'.format(self.result_folder, self.client_num)
                os.makedirs(ckpt_prefix, exist_ok=True)
                torch.save(checkpoint_dict, '{}/checkpoint-{}.pt'.format(ckpt_prefix, epoch))

            if all_done:
                # 在客户端训练结束时，比较当前轮次的最佳模型和之前轮次的最佳模型
                if self.global_best_avg_length < self.client_best_avg_length:
                    # 当前轮次的模型更好，替换旧的最佳模型
                    self.logger.info(f"Current round's best model is better than previous rounds: {self.global_best_avg_length:.4f} vs {self.client_best_avg_length:.4f}")
                    self.logger.info(f"Saving client {self.client_num}'s new best model from round {self.current_round}, epoch {self.global_best_epoch} with average length {self.global_best_avg_length:.4f}")

                    # 删除旧的最佳模型文件（如果存在）
                    if self.client_best_round is not None:
                        ckpt_prefix = '{}/client_{}'.format(self.result_folder, self.client_num)
                        old_model_path = f'{ckpt_prefix}/best_model-{self.client_best_round}-{self.client_best_epoch}.pt'
                        if os.path.exists(old_model_path):
                            try:
                                os.remove(old_model_path)
                                self.logger.info(f"Removed old best model: {old_model_path}")
                            except Exception as e:
                                self.logger.info(f"Failed to remove old model file: {str(e)}")

                    # 保存新的最佳模型
                    ckpt_prefix = '{}/client_{}'.format(self.result_folder, self.client_num)
                    os.makedirs(ckpt_prefix, exist_ok=True)

                    # 添加best_avg_length信息到模型状态中
                    best_model_state = self.global_best_model_state.copy()
                    best_model_state['best_avg_length'] = self.global_best_avg_length

                    torch.save(best_model_state, '{}/best_model-{}-{}.pt'.format(ckpt_prefix, self.current_round, self.global_best_epoch))
                else:
                    # 当前轮次的模型不如之前的最佳模型
                    self.logger.info(f"Current round's best model is not better than previous rounds: {self.global_best_avg_length:.4f} vs {self.client_best_avg_length:.4f}")
                    self.logger.info(f"Keeping previous best model from round {self.client_best_round}, epoch {self.client_best_epoch}")

                self.logger.info(" *** Training Done *** ")
                self.logger.info("Now, printing log array...")
                util_print_log_array(self.logger, self.result_log)

    def _train_one_epoch(self, epoch):
        # Prep
        ###############################################
        self.model.train()  # 设置模型为训练模式
        self.env.reset_problems()  # 为整个epoch重新生成问题实例
        episode = 0
        train_num_episode = self.trainer_params['train_episodes']

        # Initialize metrics
        length_AM = AverageMeter()  # 所有解决方案的平均路径长度
        best_length_AM = AverageMeter()  # 每个问题实例最佳解决方案的平均路径长度
        loss_AM = AverageMeter()

        # Track all lengths for this epoch
        batch_lengths = []  # 存储每个batch的平均路径长度
        batch_best_lengths = []  # 存储每个batch的最佳平均路径长度
        all_min_lengths = []  # 存储所有问题实例的最短路径长度
        best_avg_length = float('inf')  # 初始化为无穷大
        best_model_state = None  # 存储最佳模型状态

        # Training
        ###############################################
        loop_cnt = 0
        while episode < train_num_episode:
            remaining = train_num_episode - episode
            batch_size = min(self.trainer_params['train_batch_size'], remaining)

            batch_avg_length, batch_best_avg_length, batch_min_lengths, avg_loss = self._train_one_batch(batch_size, is_first_batch=(episode==0))

            # 更新平均指标
            length_AM.update(batch_avg_length, batch_size)
            best_length_AM.update(batch_best_avg_length, batch_size)
            loss_AM.update(avg_loss, batch_size)

            # 记录每个batch的路径长度和最短路径
            batch_lengths.append(batch_avg_length)
            batch_best_lengths.append(batch_best_avg_length)
            all_min_lengths.extend(batch_min_lengths.tolist())  # 将tensor转换为list并添加

            # 更新本epoch最佳模型状态（基于最佳平均性能）
            if batch_best_avg_length < best_avg_length:
                best_avg_length = batch_best_avg_length
                best_model_state = {
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'epoch': epoch,
                    'best_avg_length': best_avg_length
                }

            episode += batch_size

            # Log First 10 Batch, only at the first epoch
            if epoch == self.start_epoch:
                loop_cnt += 1
                if loop_cnt <= 10:
                    self.logger.info('Epoch {:3d}: Train {:3d}/{:3d}({:1.1f}%)  Avg Length: {:.4f}, Best Avg Length: {:.4f},  Loss: {:.4f}'
                                   .format(epoch, episode, train_num_episode,
                                         100. * episode / train_num_episode,
                                         length_AM.avg, best_length_AM.avg, loss_AM.avg))

                    # 打印当前batch的统计信息
                    self.logger.info('=== 当前Batch统计信息 ===')
                    self.logger.info(f'Batch平均路径长度: {batch_avg_length:.4f}')
                    self.logger.info(f'Batch最佳平均路径长度: {batch_best_avg_length:.4f}')
                    self.logger.info(f'Batch最短路径长度: {batch_min_lengths.min().item():.4f}')

        # 计算统计信息
        lengths = torch.tensor(batch_lengths)
        best_lengths = torch.tensor(batch_best_lengths)
        epoch_avg_length = lengths.mean().item()
        epoch_best_avg_length = best_lengths.mean().item()
        epoch_std_length = lengths.std().item()
        epoch_best_length = min(all_min_lengths)  # 仅用于记录，不用于模型保存

        # Log Once, for each epoch
        self.logger.info('Epoch {:3d}: Train ({:3.0f}%)  Avg Length: {:.4f}, Best Avg Length: {:.4f}, Std: {:.4f},  Loss: {:.4f}'
                        .format(epoch, 100. * episode / train_num_episode,
                                length_AM.avg, best_length_AM.avg, epoch_std_length, loss_AM.avg))

        # 记录本epoch最佳批次平均长度
        self.logger.info(f'Found best batch in this epoch with average length {best_avg_length:.4f}')

        # 更新全局最佳模型 (使用最佳平均长度作为指标)
        if best_avg_length < self.global_best_avg_length:
            self.global_best_avg_length = best_avg_length
            self.global_best_epoch = epoch
            self.global_best_model_state = best_model_state
            self.logger.info(f'New client best model achieved in round {self.current_round}, epoch {epoch} with best average length {best_avg_length:.4f}')

        return length_AM.avg, best_length_AM.avg, epoch_std_length, loss_AM.avg, best_avg_length

    def _train_one_batch(self, batch_size, is_first_batch=False):
        # Prep
        ###############################################
        if not is_first_batch:
            # 只在非第一个batch时加载新问题，因为第一个batch已经在reset_problems中生成了问题
            self.env.load_problems(batch_size)

        reset_state, _, _ = self.env.reset()
        self.model.pre_forward(reset_state)

        # For GFlowNet, we need to track full trajectories
        states_history = []
        actions_history = []
        log_pf_list = []
        log_pb_list = []

        # First state
        current_state = reset_state
        states_history.append(current_state)

        # POMO Rollout with GFlowNet trajectory tracking
        ###############################################
        state, reward, done = self.env.pre_step()

        while not done:
            # Get forward policy logits
            forward_logits = self.model.get_forward_logits(state)

            # Apply softmax to get probabilities
            batch_size = state.BATCH_IDX.size(0)
            pomo_size = state.BATCH_IDX.size(1)

            # Flatten for multinomial sampling
            flat_logits = forward_logits.reshape(batch_size * pomo_size, -1)

            # Create valid action mask using ninf_mask if available
            if state.ninf_mask is not None:
                flat_mask = state.ninf_mask.reshape(batch_size * pomo_size, -1)
                flat_logits = flat_logits + flat_mask

            # Get probabilities - 使用temperature参数控制策略的锐度
            temperature = self.trainer_params.get('temperature', 1.0)  # 默认值为1.0
            flat_probs = torch.softmax(flat_logits / temperature, dim=-1)

            # Implement exploration based on exploration_prob parameter
            if 'exploration_prob' in self.trainer_params and random.random() < self.trainer_params['exploration_prob']:
                # Random exploration - sample uniformly from valid actions
                # Find valid actions based on mask
                valid_actions = []
                flat_mask_np = flat_mask.cpu().numpy()

                for i in range(batch_size * pomo_size):
                    row_valid = np.where(flat_mask_np[i] != float('-inf'))[0]
                    if len(row_valid) > 0:
                        # Choose random valid action
                        valid_actions.append(np.random.choice(row_valid))
                    else:
                        # Fallback if no valid actions (shouldn't happen)
                        valid_actions.append(0)

                # Convert list to tensor
                flat_actions = torch.tensor(valid_actions, device=flat_logits.device, dtype=torch.long)
            else:
                # Sample actions from policy
                flat_actions = flat_probs.multinomial(1).squeeze(-1)

            selected = flat_actions.reshape(batch_size, pomo_size)

            # Record log probabilities for forward policy
            flat_log_pf = torch.log(flat_probs.gather(1, flat_actions.unsqueeze(-1)).squeeze(-1) + 1e-10)
            log_pf = flat_log_pf.reshape(batch_size, pomo_size)
            log_pf_list.append(log_pf)

            # Save current state and action
            actions_history.append(selected)

            # Step environment
            next_state, reward, done = self.env.step(selected)

            # If not done, compute backward policy log probabilities
            if not done:
                # Get backward policy logits based on the state *before* the action and the action *taken*
                # These logits represent P(previous_node | state, action=selected)
                backward_logits = self.model.get_backward_logits(state, selected)

                if backward_logits is not None:
                    # Apply softmax to get probabilities over possible previous nodes
                    flat_back_logits = backward_logits.reshape(batch_size * pomo_size, -1)
                    flat_back_probs = torch.softmax(flat_back_logits, dim=-1)

                    # Get log probabilities for the *actual* backward transition.
                    # The node visited *before* the 'selected' node is 'state.current_node'.
                    # We need the probability P_B(state | next_state), which corresponds to predicting
                    # 'state.current_node' given the context provided to get_backward_logits.
                    # Ensure state.current_node is not None before using it.
                    if state.current_node is not None:
                        # Flatten the previous node indices for gather
                        previous_node_indices = state.current_node.reshape(batch_size * pomo_size)

                        # Gather the log probability of the actual previous node
                        flat_log_pb = torch.log(flat_back_probs.gather(1, previous_node_indices.unsqueeze(-1)).squeeze(-1) + 1e-10)
                        log_pb = flat_log_pb.reshape(batch_size, pomo_size)
                        log_pb_list.append(log_pb)
                    else:
                        # Handle the case where current_node is None (shouldn't happen after the first step)
                        # Append zeros or handle appropriately if this case is possible
                        log_pb_list.append(torch.zeros(batch_size, pomo_size, device=selected.device))

            # Update state for next iteration
            state = next_state
            states_history.append(state)

        # Calculate Trajectory Balance Loss
        ###############################################
        # Get total forward and backward log probabilities
        total_log_pf = torch.stack(log_pf_list, dim=0).sum(dim=0)  # Shape: (batch_size, pomo_size)

        # If we collected backward log probs, use them, otherwise use zeros
        if log_pb_list:
            total_log_pb = torch.stack(log_pb_list, dim=0).sum(dim=0)  # Shape: (batch_size, pomo_size)
        else:
            total_log_pb = torch.zeros_like(total_log_pf)

        # 改进的权重计算函数 - 更平衡的权重分配
        def calculate_weights(rewards, weight_temp=0.5, best_boost=2.0):
            """计算轨迹权重，更平衡地分配权重

            Args:
                rewards: 奖励张量 [batch_size, pomo_size]
                weight_temp: softmax温度参数，控制权重分布的锐度
                best_boost: 最佳路径的额外权重提升

            Returns:
                权重张量 [batch_size, pomo_size]
            """
            # 找到每个批次中的最佳路径索引
            _, best_indices = rewards.max(dim=1, keepdim=True)  # [batch_size, 1]

            # 创建基础权重，基于奖励归一化
            # 先归一化到[0,1]范围
            min_rewards = rewards.min(dim=1, keepdim=True)[0]
            max_rewards = rewards.max(dim=1, keepdim=True)[0]
            reward_range = max_rewards - min_rewards
            # 处理所有奖励相同的情况
            reward_range = torch.where(reward_range < 1e-6, torch.ones_like(reward_range), reward_range)
            normalized_rewards = (rewards - min_rewards) / reward_range

            # 使用softmax进行更平滑的权重分配
            weights = torch.softmax(normalized_rewards / weight_temp, dim=1)

            # 为最佳路径提供适度的增强
            best_mask = torch.zeros_like(weights).scatter_(1, best_indices, 1.0)
            weights = weights + best_mask * best_boost * weights.mean(dim=1, keepdim=True)

            # 重新归一化确保每批次权重和为1
            weights = weights / weights.sum(dim=1, keepdim=True)

            return weights

        # 实现改进的TB损失
        # 使用更合理的权重参数
        weight_temp = self.trainer_params.get('weight_temp', 0.5)  # 默认值更改为0.5
        best_boost = self.trainer_params.get('best_boost', 2.0)    # 默认值更改为2.0
        weights = calculate_weights(reward, weight_temp=weight_temp, best_boost=best_boost)

        # 获取log rewards，使用更稳定的方式
        # 使用reward_scaling_factor来控制奖励的数值范围
        reward_scaling_factor = self.gflownet_params.get('reward_scaling', 1.0)
        scaled_rewards = reward * reward_scaling_factor
        log_rewards = torch.log(torch.clamp(scaled_rewards, min=1e-8))  # [batch_size, pomo_size]

        # 计算trajectory balance得分
        tb_score = total_log_pf - total_log_pb - log_rewards - self.model.logZ

        # 计算TB损失 - 使用Huber损失而不是平方损失，提高稳定性
        # Huber损失在大误差时是线性的，小误差时是平方的
        delta = 1.0  # Huber损失的阈值参数
        tb_loss = torch.where(
            tb_score.abs() < delta,
            0.5 * tb_score.pow(2),  # 小误差使用平方
            delta * (tb_score.abs() - 0.5 * delta)  # 大误差使用线性
        )

        # 添加路径长度直接优化项 - 增加权重
        distances = self.env._get_travel_distance()
        # 使用更大的权重来直接优化路径长度
        length_weight = self.gflownet_params.get('length_weight', 0.1)  # 默认值0.1，比原来的0.01大10倍
        length_loss = distances.mean() * length_weight

        # 应用权重并计算加权平均损失
        weighted_loss = (tb_loss * weights).sum() / batch_size + length_loss

        # 添加logZ正则化 - 使用更小的正则化系数
        logz_reg_coef = self.gflownet_params.get('logz_reg', 0.001)  # 默认值更改为0.001
        logz_reg = logz_reg_coef * self.model.logZ.pow(2)
        total_loss = weighted_loss + logz_reg

        # 反向传播
        self.model.zero_grad()
        total_loss.backward()

        # 梯度裁剪 - 对所有参数
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

        # 改进的logZ梯度处理
        if hasattr(self.model, 'logZ'):
            # 使用自适应梯度裁剪，基于当前logZ值的大小
            logz_value = self.model.logZ.item()
            # 较大的logZ值使用较小的裁剪阈值，较小的logZ值使用较大的裁剪阈值
            clip_value = min(0.2, max(0.05, abs(logz_value) * 0.05))
            torch.nn.utils.clip_grad_value_([self.model.logZ], clip_value)

            # 记录裁剪前的梯度值（用于调试）
            if self.model.logZ.grad is not None:
                logz_grad = self.model.logZ.grad.item()
                self.logger.debug(f"logZ gradient before clipping: {logz_grad:.6f}")

        self.optimizer.step()

        # 记录logZ值变化
        if hasattr(self.model, 'logZ'):
            # 确保logZ不会变得过大或过小
            with torch.no_grad():
                # 限制logZ的范围在合理区间内
                min_logz = np.log(0.1)  # 下限
                max_logz = np.log(self.env_params['problem_size'] * 10.0)  # 上限
                clamped_logz = torch.clamp(self.model.logZ, min=min_logz, max=max_logz)
                if self.model.logZ.item() != clamped_logz.item():
                    self.model.logZ.copy_(clamped_logz)
                    self.logger.info(f"logZ clamped to range [{min_logz:.4f}, {max_logz:.4f}]")

            self.logger.info(f"logZ: {self.model.logZ.item():.4f}")

        # 计算平均路径长度
        distances = self.env._get_travel_distance()  # 获取当前路径的距离
        batch_avg_length = distances.mean().item()  # 计算平均距离

        # 计算每个问题实例的最短路径长度
        batch_min_lengths = distances.min(dim=1)[0]  # 每个批次的最短距离 [batch_size]

        # 计算最佳路径的平均长度 (与原始FedPOMO的score计算方式一致)
        batch_best_avg_length = batch_min_lengths.mean().item()

        return batch_avg_length, batch_best_avg_length, batch_min_lengths, total_loss.item()

    def get_best_model_length(self):
        """返回当前最佳模型的平均路径长度"""
        if hasattr(self, 'global_best_avg_length'):
            return self.global_best_avg_length
        else:
            # 如果没有记录最佳平均长度，返回无穷大表示没有有效模型
            return float('inf')

    def _initialize_model_weights(self):
        """改进的模型参数初始化方法

        使用更稳定的初始化方法，针对不同类型的层使用不同的初始化策略。
        对于GFlowNet特别重要的logZ参数使用更精细的初始化。
        """
        # 初始化不同类型的层
        for name, module in self.model.named_modules():
            # 线性层使用Kaiming初始化
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.kaiming_uniform_(module.weight, a=0.01, nonlinearity='relu')
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

            # 注意力层的初始化
            elif "attention" in name.lower() and hasattr(module, 'weight'):
                # 注意力权重使用较小的初始值
                torch.nn.init.xavier_uniform_(module.weight, gain=0.01)
                if hasattr(module, 'bias') and module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

        # 对于没有被上面处理的权重参数
        for name, param in self.model.named_parameters():
            if 'weight' in name and param.requires_grad and param.grad is None:
                if len(param.shape) >= 2:  # 对于二维或更高维的权重矩阵
                    torch.nn.init.xavier_uniform_(param, gain=0.01)
                else:  # 对于一维的权重
                    torch.nn.init.normal_(param, mean=0.0, std=0.01)
            elif 'bias' in name and param.requires_grad and param.grad is None:
                torch.nn.init.zeros_(param)

        # 初始化logZ参数，使用更精细的初始值估计
        if hasattr(self.model, 'logZ'):
            with torch.no_grad():
                # 基于问题规模和分布类型估计合理的初始logZ值
                problem_size = self.env_params['problem_size']
                distribution = self.env_params['distribution']

                # 不同分布类型的TSP问题可能有不同的复杂度
                # 根据分布类型调整初始logZ值
                if distribution == 'uniform':
                    # 均匀分布的TSP问题
                    base_factor = 4.0
                elif distribution == 'cluster':
                    # 聚类分布的TSP问题通常有更短的最优路径
                    base_factor = 3.0
                elif distribution == 'gaussian':
                    # 高斯分布的TSP问题
                    base_factor = 5.0
                else:
                    # 默认情况
                    base_factor = 4.0

                # 计算初始logZ值
                init_value = np.log(problem_size * base_factor)

                # 应用初始值
                self.model.logZ.data = torch.tensor(init_value, device=self.model.logZ.device)
                self.logger.info(f"Initialized logZ to {init_value:.4f} for {distribution} distribution")





