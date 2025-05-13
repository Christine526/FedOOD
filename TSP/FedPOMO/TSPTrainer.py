import os
import torch
from logging import getLogger

from TSPEnv import TSPEnv as Env
from TSPModel import TSPModel as Model

from torch.optim import Adam as Optimizer
from torch.optim.lr_scheduler import MultiStepLR as Scheduler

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
        self.device = device

        # Main Components
        self.model = Model(**self.model_params)
        self.env = Env(**self.env_params)
        self.optimizer = Optimizer(self.model.parameters(), **self.optimizer_params['optimizer'])
        self.scheduler = Scheduler(self.optimizer, **self.optimizer_params['scheduler'])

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

    def run(self): #是训练过程的主要函数。它会根据训练参数中的指定的训练轮数（epochs，也就是论文中的T），循环执行每个 epoch 的训练过程。在每个 epoch 中，会进行学习率衰减（如果有的话），调用 _train_one_epoch 方法进行训练，并记录训练得分和损失等信息。同时，它还会根据指定的间隔保存模型和日志图像，以及在训练完成后打印训练日志。
        self.time_estimator.reset(self.start_epoch)
        for epoch in range(self.start_epoch, self.trainer_params['epochs']+1): #论文中的算法1循环
            self.logger.info('=================================================================')

            # LR Decay
            # self.scheduler.step()

            # Train
            train_score, train_loss = self._train_one_epoch(epoch) #共生成epochs × train_episodes个随机的TSP问题实例，每个实例的节点数为problem_size
            
            # LR Decay
            self.scheduler.step()
            
            self.result_log.append('train_score', epoch, train_score)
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
#执行一个 epoch 的训练过程。它会调用 _train_one_batch 方法来对批次中的问题进行训练，计算平均得分和平均损失，并在每个 epoch 结束时记录这些信息。该方法还在第一个 epoch 中，对前 10 个批次的训练信息进行日志记录。
    def _train_one_epoch(self, epoch): 

        score_AM = AverageMeter()
        loss_AM = AverageMeter()

        train_num_episode = self.trainer_params['train_episodes']
        episode = 0
        loop_cnt = 0
        while episode < train_num_episode:

            remaining = train_num_episode - episode
            batch_size = min(self.trainer_params['train_batch_size'], remaining)

            avg_score, avg_loss = self._train_one_batch(batch_size) #每轮episode都会生成batch_size个TSP问题实例，episode的增长步长是batch_size
            score_AM.update(avg_score, batch_size)
            loss_AM.update(avg_loss, batch_size)

            episode += batch_size

            # Log First 10 Batch, only at the first epoch
            if epoch == self.start_epoch:
                loop_cnt += 1
                if loop_cnt <= 10:
                    self.logger.info('Epoch {:3d}: Train {:3d}/{:3d}({:1.1f}%)  Score: {:.4f},  Loss: {:.4f}'
                                     .format(epoch, episode, train_num_episode, 100. * episode / train_num_episode,
                                             score_AM.avg, loss_AM.avg))

        # Log Once, for each epoch
        self.logger.info('Epoch {:3d}: Train ({:3.0f}%)  Score: {:.4f},  Loss: {:.4f}'
                         .format(epoch, 100. * episode / train_num_episode,
                                 score_AM.avg, loss_AM.avg))

        return score_AM.avg, loss_AM.avg
#执行一个批次（batch）的训练过程。首先，它准备训练所需的组件和数据，然后使用模型进行 POMO Rollout，计算损失和得分，进行反向传播更新模型。最后，它返回该批次的平均得分和平均损失。
    def _train_one_batch(self, batch_size):

        # Prep
        ###############################################
        self.model.train()
        self.env.load_problems(batch_size)
        reset_state, _, _ = self.env.reset()
        self.model.pre_forward(reset_state)

        prob_list = torch.zeros(size=(batch_size, self.env.pomo_size, 0))
        # shape: (batch, pomo, 0~problem)
        
        # 初始化用于存储每步奖励的张量
        step_rewards = torch.zeros(size=(batch_size, self.env.pomo_size, self.env.problem_size), 
                                  device=self.device)
        # shape: (batch, pomo, problem_size)
        
        # POMO Rollout
        ###############################################
        state, reward, done = self.env.pre_step()
        step_idx = 0  # 用于跟踪当前步骤索引
        
        while not done:
            selected, prob = self.model(state)
            # shape: (batch, pomo)
            state, reward, done = self.env.step(selected)
            
            # 收集每步的即时奖励
            step_rewards[:, :, step_idx] = reward
            
            prob_list = torch.cat((prob_list, prob[:, :, None]), dim=2)
            step_idx += 1
        
        # 计算Step-wise Discounted Returns (Gt)
        ###############################################
        # 设置折扣因子gamma（TSP通常使用1.0，表示无折扣）
        gamma = 1.0
        
        # 计算step-wise的Gt（从后向前）
        step_wise_Gt = torch.zeros_like(step_rewards)
        step_wise_Gt[:, :, -1] = step_rewards[:, :, -1]  # 最后一步的Gt就是其即时奖励
        
        for t in range(self.env.problem_size - 2, -1, -1):
            step_wise_Gt[:, :, t] = step_rewards[:, :, t] + gamma * step_wise_Gt[:, :, t+1]
        
        # Loss
        ###############################################
        # 计算step-wise的优势函数和概率日志
        step_wise_log_prob = prob_list.log()
        # shape: (batch, pomo, problem_size)
        
        # 修改：使用完整回路距离作为奖励
        # 获取完整回路距离（包括返回起点）
        complete_tour_distances = self.env._get_travel_distance()  # 正值，表示距离
        complete_tour_rewards = -complete_tour_distances  # 负值，表示奖励
        
        # 更新：使用完整回路奖励计算优势
        advantage = complete_tour_rewards - complete_tour_rewards.mean(dim=1, keepdim=True)
        # shape: (batch, pomo)
        
        # 计算每一步的优势值（根据完整回路）
        # 将advantage扩展到每一步
        step_wise_advantage = advantage.unsqueeze(2).expand_as(step_wise_log_prob)
        
        # 计算step-wise的损失
        step_wise_loss = -step_wise_advantage * step_wise_log_prob
        # shape: (batch, pomo, problem)
        
        # 在所有步骤上求和并求平均
        loss_sum_over_steps = step_wise_loss.sum(dim=2)
        # shape: (batch, pomo)
        loss_mean = loss_sum_over_steps.mean()
        
        # Score
        ###############################################
        # 修改：使用完整回路距离计算得分
        max_pomo_reward, _ = complete_tour_rewards.max(dim=1)  # 获取每个问题实例的最佳POMO轨迹回报
        score_mean = -max_pomo_reward.float().mean()  # 取负值使得得分为正值
        
        # Step & Return
        ###############################################
        self.model.zero_grad()
        loss_mean.backward()
        self.optimizer.step()
        
        return score_mean.item(), loss_mean.item()
    
    

    
 
