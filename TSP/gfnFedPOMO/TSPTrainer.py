import os
import torch
from logging import getLogger

from TSPGFlowNetEnv import TSPGFlowNetEnv, TSPEnvAdapter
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
                 client_num):

        # save arguments
        self.env_params = env_params
        self.model_params = model_params
        self.optimizer_params = optimizer_params
        self.trainer_params = trainer_params

        # result folder, logger
        self.logger = getLogger(name='trainer')
        self.result_folder = get_result_folder()
        self.result_log = LogData()
        self.client_num = client_num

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

        # Enable GFlowNet mode
        self.model_params['use_gflownet'] = True
        
        # Main Components
        self.model = Model(**self.model_params)
        
        # Initialize GFlowNet environment
        self.gfn_env = TSPGFlowNetEnv(
            problem_size=env_params['problem_size'],
            pomo_size=env_params['pomo_size'] if 'pomo_size' in env_params else None,
            device=device
        )
        # Create compatibility layer with original environment interface
        self.env = TSPEnvAdapter(self.gfn_env)
        
        self.optimizer = Optimizer(self.model.parameters(), **self.optimizer_params['optimizer'])
        self.scheduler = Scheduler(self.optimizer, **self.optimizer_params['scheduler'])

        # GFlowNet parameters
        self.log_reward_clip_min = -100.0  # Prevent extreme negative values
        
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

    def run(self):
        self.time_estimator.reset(self.start_epoch)
        for epoch in range(self.start_epoch, self.trainer_params['epochs']+1): #论文中的算法1循环
            self.logger.info('=================================================================')

            # Train
            mean_length, best_length, std_length, train_loss = self._train_one_epoch(epoch)
            
            # LR Decay
            self.scheduler.step()
            
            # 记录所有指标
            self.result_log.append('train_mean_length', epoch, mean_length)
            self.result_log.append('train_best_length', epoch, best_length)
            self.result_log.append('train_std_length', epoch, std_length)
            self.result_log.append('train_loss', epoch, train_loss)

            ############################
            # Logs & Checkpoint
            ############################
            elapsed_time_str, remain_time_str = self.time_estimator.get_est_string(epoch, self.trainer_params['epochs'])
            self.logger.info("Epoch {:3d}/{:3d}: Time Est.: Elapsed[{}], Remain[{}]".format(
                epoch, self.trainer_params['epochs'], elapsed_time_str, remain_time_str))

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
        length_AM = AverageMeter()
        loss_AM = AverageMeter()
        
        # Track all lengths for this epoch
        batch_lengths = []  # 存储每个batch的平均路径长度
        all_min_lengths = []  # 存储所有问题实例的最短路径长度
        best_avg_length = float('inf')  # 初始化为无穷大
        best_model_state = None  # 存储最佳模型状态
        
        # Training
        ###############################################
        loop_cnt = 0
        while episode < train_num_episode:
            remaining = train_num_episode - episode
            batch_size = min(self.trainer_params['train_batch_size'], remaining)
            
            batch_avg_length, batch_min_lengths, avg_loss = self._train_one_batch(batch_size, is_first_batch=(episode==0))
            length_AM.update(batch_avg_length, batch_size)
            loss_AM.update(avg_loss, batch_size)
            
            # 记录每个batch的路径长度和最短路径
            batch_lengths.append(batch_avg_length)
            all_min_lengths.extend(batch_min_lengths.tolist())  # 将tensor转换为list并添加
            
            # 更新最佳模型状态（基于平均性能）
            if batch_avg_length < best_avg_length:
                best_avg_length = batch_avg_length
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
                    self.logger.info('Epoch {:3d}: Train {:3d}/{:3d}({:1.1f}%)  Length: {:.4f},  Loss: {:.4f}'
                                   .format(epoch, episode, train_num_episode,
                                         100. * episode / train_num_episode,
                                         length_AM.avg, loss_AM.avg))
                    
                    # 打印当前batch的统计信息
                    self.logger.info('=== 当前Batch统计信息 ===')
                    self.logger.info(f'Batch平均路径长度: {batch_avg_length:.4f}')
                    self.logger.info(f'Batch最短路径长度: {batch_min_lengths.min().item():.4f}')
        
        # 计算统计信息
        lengths = torch.tensor(batch_lengths)
        epoch_avg_length = lengths.mean().item()
        epoch_std_length = lengths.std().item()
        epoch_best_length = min(all_min_lengths)  # 仅用于记录，不用于模型保存
        
        # Log Once, for each epoch
        self.logger.info('Epoch {:3d}: Train ({:3.0f}%)  Avg Length: {:.4f}, Best Length: {:.4f}, Std: {:.4f},  Loss: {:.4f}'
                        .format(epoch, 100. * episode / train_num_episode,
                                epoch_avg_length, epoch_best_length, epoch_std_length, loss_AM.avg))

        # 保存最佳模型状态
        if best_model_state is not None:
            ckpt_prefix = '{}/client_{}'.format(self.result_folder, self.client_num)
            os.makedirs(ckpt_prefix, exist_ok=True)
            torch.save(best_model_state, '{}/best_model-{}.pt'.format(ckpt_prefix, epoch))
            self.logger.info(f'Saved best model with average length {best_avg_length:.4f}')

        return epoch_avg_length, epoch_best_length, epoch_std_length, loss_AM.avg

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
            
            # Get probabilities
            flat_probs = torch.softmax(flat_logits, dim=-1)
            
            # Sample actions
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
                # Get backward policy logits
                backward_logits = self.model.get_backward_logits(state, selected)
                
                if backward_logits is not None:
                    # Apply softmax to get probabilities
                    flat_back_logits = backward_logits.reshape(batch_size * pomo_size, -1)
                    flat_back_probs = torch.softmax(flat_back_logits, dim=-1)
                    
                    # Get log probabilities for the taken backward action
                    # This is simplified - in a real implementation, you'd identify the correct backward action
                    # For now, we'll assume the backward action is the last city visited
                    backward_actions = torch.zeros_like(flat_actions)  # Placeholder
                    flat_log_pb = torch.log(flat_back_probs.gather(1, backward_actions.unsqueeze(-1)).squeeze(-1) + 1e-10)
                    log_pb = flat_log_pb.reshape(batch_size, pomo_size)
                    log_pb_list.append(log_pb)
            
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
        
        # Get log rewards (clamped for stability)
        # In GFlowNet, we want to maximize the reward for shorter paths
        # reward is already the negative distance in TSPGFlowNetEnv
        log_rewards = torch.log(torch.clamp(-reward, min=1e-10))  
        log_rewards = torch.clamp(log_rewards, min=self.log_reward_clip_min)
        
        # Compute trajectory balance score
        # TB score = log P_F(τ) - log P_B(τ) - log R(τ) - log Z
        tb_score = total_log_pf - total_log_pb - log_rewards - self.model.logZ
        
        # Compute squared loss
        loss = tb_score.pow(2).mean()
        
        # Compute path lengths for monitoring
        distances = self.env._get_travel_distance()
        print("\n=== 路径长度计算调试信息 ===")
        print(f"当前batch所有路径长度:\n{distances}")
        
        # 每个问题实例的最短路径长度
        batch_min_lengths, _ = distances.min(dim=1)  # [batch_size]
        print(f"每个问题的最短路径长度: {batch_min_lengths}")
        
        # 当前批次所有问题的平均最短路径长度
        batch_avg_length = batch_min_lengths.float().mean()  # 标量
        print(f"当前批次平均路径长度: {batch_avg_length.item()}")
        
        # Keep reward for GFlowNet training
        max_pomo_reward, _ = reward.max(dim=1)
        
        # Optimizer Step
        self.model.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return batch_avg_length.item(), batch_min_lengths, loss.item()
    
    

    
 
