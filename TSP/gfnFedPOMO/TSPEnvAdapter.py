import torch
from TSPGFlowNetEnv import TSPGFlowNetEnv
from TSProblemDef import get_random_problems

class TSPEnvAdapter:
    """适配器类，使TSPGFlowNetEnv兼容原始FedPOMO接口"""
    
    def __init__(self, gfn_env):
        self.gfn_env = gfn_env
        self.problem_size = gfn_env.problem_size
        self.pomo_size = gfn_env.pomo_size
        self.batch_size = gfn_env.batch_size
        # 明确从GFlowNet环境获取分布类型
        self.distribution = gfn_env.distribution if hasattr(gfn_env, 'distribution') else 'uniform'
        
        # 创建索引
        self.BATCH_IDX = torch.arange(self.batch_size)[:, None].expand(self.batch_size, self.pomo_size)
        self.POMO_IDX = torch.arange(self.pomo_size)[None, :].expand(self.batch_size, self.pomo_size)
        
        # 动态状态
        self.selected_count = None
        self.current_node = None
        self.selected_node_list = None
        self.step_state = None
        self.problems = gfn_env.city_coords
        
        # 便于训练器访问
        self.trainer = None
        
    def set_trainer(self, trainer):
        """设置trainer引用以便访问配置参数"""
        self.trainer = trainer
        
    def load_problems(self, batch_size, aug_factor=1):
        """加载问题实例
        
        Args:
            batch_size: 批次大小
            aug_factor: 数据增强因子，默认为1（不增强）
            
        Note:
            使用与GFlowNet环境相同的分布类型生成问题
        """
        if aug_factor > 1:
            if aug_factor == 8:
                from TSProblemDef import augment_xy_data_by_8_fold
                self.problems = augment_xy_data_by_8_fold(self.problems)
                self.batch_size = batch_size * 8
            else:
                raise NotImplementedError
        else:
            self.batch_size = batch_size
            # 重新生成问题实例，使用与GFlowNet环境相同的分布
            self.problems = get_random_problems(
                batch_size=batch_size,
                problem_size=self.problem_size,
                distribution=self.distribution  # 使用保存的分布类型
            ).to(self.problems.device)
            
        # 更新索引
        self.BATCH_IDX = torch.arange(self.batch_size)[:, None].expand(self.batch_size, self.pomo_size)
        self.POMO_IDX = torch.arange(self.pomo_size)[None, :].expand(self.batch_size, self.pomo_size)
    
    def reset(self):
        """重置环境状态"""
        self.selected_count = 0
        self.current_node = None
        self.selected_node_list = torch.zeros((self.batch_size, self.pomo_size, 0), 
                                             dtype=torch.long, 
                                             device=self.problems.device)
        
        # 创建步骤状态
        from dataclasses import dataclass
        
        @dataclass
        class Step_State:
            BATCH_IDX: torch.Tensor
            POMO_IDX: torch.Tensor
            current_node: torch.Tensor = None
            ninf_mask: torch.Tensor = None
            
        self.step_state = Step_State(
            BATCH_IDX=self.BATCH_IDX, 
            POMO_IDX=self.POMO_IDX,
            ninf_mask=torch.zeros((self.batch_size, self.pomo_size, self.problem_size),
                                 device=self.problems.device)
        )
        
        @dataclass
        class Reset_State:
            problems: torch.Tensor
            
        return Reset_State(self.problems), None, False
    
    def pre_step(self):
        """准备执行步骤"""
        return self.step_state, None, False
    
    def step(self, selected):
        """执行一个步骤"""
        # selected.shape: (batch, pomo)
        self.selected_count += 1
        self.current_node = selected
        
        # 更新选择的节点列表
        self.selected_node_list = torch.cat(
            (self.selected_node_list, self.current_node[:, :, None]), 
            dim=2
        )
        
        # 更新步骤状态
        self.step_state.current_node = self.current_node
        self.step_state.ninf_mask[self.BATCH_IDX, self.POMO_IDX, self.current_node] = float('-inf')
        
        # 返回值
        done = (self.selected_count == self.problem_size)
        if done:
            # 将张量转换为TSPStates对象
            states = self.gfn_env.states_from_tensor(self.selected_node_list)
            
            # 使用trainer中传递的alpha和base参数
            if self.trainer and hasattr(self.trainer, 'alpha') and hasattr(self.trainer, 'base'):
                # 使用自定义参数
                distances = self.gfn_env._get_travel_distance(self.selected_node_list)
                reward = self.gfn_env.convert_tsp_reward(
                    distances,
                    alpha=self.trainer.alpha,
                    base=self.trainer.base
                )
            else:
                # 使用默认参数
                reward = self.gfn_env.reward(states)
        else:
            reward = None
            
        return self.step_state, reward, done
    
    def _get_travel_distance(self):
        """计算旅行距离，使用GFlowNet环境的距离计算函数"""
        # 将selected_node_list重塑为GFlowNet环境期望的格式
        tours = self.selected_node_list  # [batch_size, pomo_size, problem_size]
        return self.gfn_env._get_travel_distance(tours)
    
    def reset_problems(self):
        """重新生成新的问题实例"""
        from TSProblemDef import get_random_problems
        self.problems = get_random_problems(
            batch_size=self.batch_size,
            problem_size=self.problem_size,
            distribution=self.distribution
        ).to(self.problems.device)
        
    def evaluate(self, model, num_problems=200, test_batch_size=10):
        """评估模型性能"""
        total_length = 0.0
        batches = num_problems // test_batch_size
        
        with torch.no_grad():
            model.eval()
            for i in range(batches):
                remaining = min(test_batch_size, num_problems - i * test_batch_size)
                if remaining <= 0:
                    break
                    
                # 重置环境
                self.load_problems(remaining)
                reset_state, _, _ = self.reset()
                
                # 使用模型的预处理
                model.pre_forward(reset_state)
                
                # 初始状态
                state, reward, done = self.pre_step()
                
                # 使用模型进行推理
                while not done:
                    # 获取模型输出的概率
                    logits = model.get_forward_logits(state)
                    
                    # 使用argmax策略选择动作
                    action = torch.argmax(logits, dim=2)
                    
                    # 执行动作
                    state, reward, done = self.step(action)
                
                # 计算这个批次的平均路径长度
                distances = self._get_travel_distance()  # 直接获取实际距离
                batch_avg_length = distances.mean().item()
                
                # 累加长度
                total_length += batch_avg_length * remaining
        
        # 返回平均长度
        avg_length = total_length / num_problems
        model.train()
        
        return avg_length 