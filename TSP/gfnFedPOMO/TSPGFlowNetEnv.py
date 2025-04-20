from typing import Tuple, Optional
import torch
from gfn.env import DiscreteEnv
from gfn.states import DiscreteStates
from gfn.actions import Actions
from TSProblemDef import get_random_problems

class TSPStates(DiscreteStates):
    """TSP问题的状态表示
    
    状态表示为长度为problem_size的路径张量，其中：
    - 路径中的值表示访问的城市ID
    - -1表示尚未访问的位置
    - 例如：[3, 1, 5, -1, -1]表示已访问城市3,1,5，还有两个城市未访问
    """
    state_shape = None  # 将在make_states_class中被设置
    
    def __init__(self, tensor: torch.Tensor, forward_masks: Optional[torch.Tensor] = None, 
                 backward_masks: Optional[torch.Tensor] = None):
        """初始化TSP状态
        
        Args:
            tensor: 状态张量，形状为[batch_size, problem_size]
            forward_masks: 前向动作掩码
            backward_masks: 后向动作掩码
        """
        super().__init__(tensor, forward_masks, backward_masks)
        
    def is_terminal(self) -> torch.BoolTensor:
        """判断状态是否为终止状态（所有城市都被访问）"""
        return (self.tensor >= 0).all(dim=-1)
    
    def get_visited_mask(self) -> torch.BoolTensor:
        """获取每个状态中已访问城市的掩码"""
        batch_size = self.tensor.shape[0]
        problem_size = self.tensor.shape[1]
        device = self.tensor.device
        
        # 创建一个所有城市的掩码矩阵
        all_cities_mask = torch.zeros((batch_size, problem_size), 
                                     dtype=torch.bool, 
                                     device=device)
        
        # 标记已访问的城市
        for i in range(batch_size):
            # 获取非负值的索引（已访问的城市）
            visited_indices = torch.where(self.tensor[i] >= 0)[0]
            if len(visited_indices) > 0:
                # 获取已访问的城市ID，并确保它们在有效范围内
                visited = self.tensor[i][visited_indices]
                valid_visits = visited[visited < problem_size]
                if len(valid_visits) > 0:
                    all_cities_mask[i].scatter_(0, valid_visits, True)
                
        return all_cities_mask
    
    def get_current_position(self) -> torch.Tensor:
        """获取当前路径的位置索引（-1的第一个位置）"""
        first_neg_idx = (self.tensor == -1).long().argmax(dim=-1)
        return first_neg_idx

    def reset(self, batch_shape: Tuple[int, ...], random: bool = False, sink: bool = False):
        states = super().reset(batch_shape, random, sink)
        return states

class TSPGFlowNetEnv(DiscreteEnv):
    """TSP问题的GFlowNet环境
    
    用于求解旅行商问题（TSP）的GFlowNet环境。状态表示为部分路径，
    动作表示选择下一个要访问的城市。环境支持多起点策略（POMO）。
    """
    def __init__(
        self, 
        problem_size: int,
        pomo_size: int = None,
        city_coords: Optional[torch.Tensor] = None,
        distribution: str = 'uniform',
        batch_size: int = 1,
        device: torch.device = torch.device('cpu')
    ):
        """初始化TSP环境
        
        Args:
            problem_size: TSP问题中城市的数量
            pomo_size: 多起点数量（POMO）
            city_coords: 城市坐标，形状为[batch_size, problem_size, 2]
            distribution: 城市坐标分布类型
            batch_size: 批次大小
            device: 计算设备
        """
        self.problem_size = problem_size
        # 如果没有指定pomo_size，默认设为与problem_size相同
        self.pomo_size = problem_size if pomo_size is None else pomo_size
        self.batch_size = batch_size
        self._device = device
        # 保存分布类型
        self.distribution = distribution
        
        # 初始状态：全部为-1的张量，表示所有城市都未访问
        s0 = torch.full((problem_size,), fill_value=-1, dtype=torch.long, device=device)
        
        # 终止状态：一个特殊值表示完成的路径（实际上不会使用）
        sf = torch.full((problem_size,), fill_value=-2, dtype=torch.long, device=device)
        
        # 设置城市坐标
        if city_coords is not None:
            if city_coords.dim() == 3:  # [batch_size, problem_size, 2]
                self.city_coords = city_coords.to(device)
            else:  # [problem_size, 2]
                self.city_coords = city_coords.unsqueeze(0).to(device)
                
            # 确保city_coords的形状正确
            if self.city_coords.shape[1] != problem_size:
                raise ValueError(f"city_coords的第二维应为problem_size({problem_size})，"
                               f"但得到了{self.city_coords.shape[1]}")
        else:
            # 生成batch_size个问题实例
            self.city_coords = get_random_problems(batch_size, problem_size, 
                                                 distribution=distribution).to(device)
            
        # 初始化父类
        super().__init__(
            n_actions=problem_size + 1,  # 在 GFlowNet 框架内部默认额外添加了一个"exit"动作
            s0=s0,
            state_shape=(problem_size,),  # 状态形状就是路径长度
            sf=sf,
        )
        
    def make_states_class(self) -> type[DiscreteStates]:
        """返回状态类"""
        class EnvTSPStates(TSPStates):
            state_shape = self.state_shape
            s0 = self.s0
            sf = self.sf
            n_actions = self.n_actions
        
        return EnvTSPStates
    
    def make_random_states_tensor(self, batch_shape: Tuple[int, ...]) -> torch.Tensor:
        """创建随机状态张量
        
        Args:
            batch_shape: 批次形状
            
        Returns:
            随机状态张量，形状为[*batch_shape, problem_size]
        """
        # 创建全-1张量
        states = torch.full(batch_shape + (self.problem_size,), 
                          fill_value=-1, 
                          dtype=torch.long,
                          device=self._device)
        
        # 随机确定已访问城市的数量（至少访问1个，最多访问problem_size-1个）
        visited_count = torch.randint(1, self.problem_size, batch_shape, device=self._device)
        
        # 为每个样本生成随机排列的城市ID
        for idx in torch.ndindex(batch_shape):
            # 获取这个样本要访问的城市数量
            count = visited_count[idx]
            
            # 生成随机排列的城市ID
            perm = torch.randperm(self.problem_size, device=self._device)[:count]
            
            # 填充状态张量
            states[idx][:count] = perm
            
        return states
    
    def update_masks(self, states: TSPStates) -> None:
        """更新状态的动作掩码
        
        Args:
            states: 状态对象
        """
        # 获取已访问城市的掩码
        visited_mask = states.get_visited_mask()  # [batch_size, problem_size]
        
        # 创建前向和后向掩码 - 注意后向掩码形状应该是(batch_size, self.n_actions - 1)
        batch_size = states.tensor.shape[0]
        forward_masks = torch.ones((batch_size, self.n_actions), dtype=torch.bool, device=states.tensor.device)
        backward_masks = torch.zeros((batch_size, self.n_actions - 1), dtype=torch.bool, device=states.tensor.device)
        
        for i in range(batch_size):
            # 修复：确保索引范围正确
            valid_size = min(self.problem_size, visited_mask.shape[1])
            forward_masks[i, :valid_size][visited_mask[i, :valid_size]] = False
        
        # 对于每个样本，计算后向掩码
        for i in range(batch_size):
            # 获取当前位置
            curr_pos = states.get_current_position()[i]
            
            # 检查并处理多维张量情况
            if curr_pos.dim() > 0 and curr_pos.numel() > 1:
                curr_pos = curr_pos[0].item()
            else:
                curr_pos = curr_pos.item()
            
            # 如果curr_pos > 0，说明可以回退到前一个城市
            if curr_pos > 0:
                # 获取该位置的城市ID
                prev_city = states.tensor[i, curr_pos-1].item()
                # 确保索引在有效范围内，注意这里不包括exit动作
                if prev_city < self.n_actions - 1:
                    backward_masks[i, prev_city] = True
        
        # 设置掩码到状态对象
        states.forward_masks = forward_masks
        states.backward_masks = backward_masks
        
        # 允许在终止状态下exit
        is_terminal = states.is_terminal().to(states.tensor.device)
        states.set_exit_masks(is_terminal)
    
    def step(self, states: TSPStates, actions: Actions) -> torch.Tensor:
        """在环境中执行一步
        
        将选定的城市添加到路径中的下一个位置
        
        Args:
            states: 当前状态
            actions: 选择的动作（城市ID）
            
        Returns:
            更新后的状态张量
        """
        # 复制当前状态
        new_states = states.tensor.clone()
        
        # 对每个样本单独处理
        for i in range(states.batch_shape[0]):
            # 找到第一个-1的位置
            insert_pos = (new_states[i] == -1).nonzero(as_tuple=True)[0]
            if len(insert_pos) > 0:
                insert_pos = insert_pos[0].item()
                # 在该位置插入选定的城市ID
                new_states[i, insert_pos] = actions.tensor[i]
                
        return new_states
    
    def backward_step(self, states: TSPStates, actions: Actions) -> torch.Tensor:
        """在环境中执行反向一步
        
        移除路径中的最后一个城市
        
        Args:
            states: 当前状态
            actions: 选择的动作（这里实际上没有使用）
            
        Returns:
            更新后的状态张量
        """
        # 复制当前状态
        new_states = states.tensor.clone()
        
        # 对每个样本单独处理
        for i in range(states.batch_shape[0]):
            # 找到最后一个非-1的位置
            last_pos = (new_states[i] >= 0).nonzero(as_tuple=True)[0]
            if len(last_pos) > 0:
                last_pos = last_pos[-1].item()
                # 将该位置设为-1，表示移除
                new_states[i, last_pos] = -1
                
        return new_states
    
    def _get_travel_distance(self, tours: torch.Tensor) -> torch.Tensor:
        """计算路径的总长度"""
        
        # 检查维度并自动调整形状
        if tours.dim() == 2:
            # 如果是2D张量 [batch_size*pomo_size, problem_size]，则重塑为3D
            #  GFlowNet模板里，会有代码来 flatten 状态，使之变为[batch_size * pomo_size, problem_size]，需要reshape回去
            total_size, problem_size = tours.shape
            batch_size = total_size // self.pomo_size
            tours = tours.view(batch_size, self.pomo_size, problem_size)
        
        # 现在tours保证是3D形状: [batch_size, pomo_size, problem_size]
        batch_size, curr_pomo_size, problem_size = tours.shape
        device = tours.device
        
        # 创建用于gather操作的索引
        gathering_index = tours.unsqueeze(3).expand(batch_size, curr_pomo_size, problem_size, 2)
        # shape: (batch, pomo, problem, 2)
        
        # 扩展城市坐标以匹配索引大小
        # 确保city_coords的第一维大小充足，如果不够则循环使用
        if self.city_coords.shape[0] < batch_size:
            # 如果批次大小大于城市坐标的第一维，则需要扩展
            repeat_factor = (batch_size + self.city_coords.shape[0] - 1) // self.city_coords.shape[0]
            expanded_coords = self.city_coords.repeat(repeat_factor, 1, 1)
            # 截取需要的部分
            expanded_coords = expanded_coords[:batch_size]
        else:
            expanded_coords = self.city_coords[:batch_size]
            
        # 将城市坐标扩展到所有POMO路径
        seq_expanded = expanded_coords[:, None, :, :].expand(batch_size, curr_pomo_size, problem_size, 2)
        
        # 使用gather根据tours索引重排城市坐标
        ordered_seq = seq_expanded.gather(dim=2, index=gathering_index)
        # shape: (batch, pomo, problem, 2)
        
        # 计算相邻城市之间的距离
        rolled_seq = ordered_seq.roll(dims=2, shifts=-1)
        segment_lengths = ((ordered_seq - rolled_seq)**2).sum(3).sqrt()
        # shape: (batch, pomo, problem)
        
        # 计算总距离
        total_dists = segment_lengths.sum(2)
        # shape: (batch, pomo)
        
        return total_dists

    def convert_tsp_reward(self, distances: torch.Tensor, alpha: float = 5.0, base: float = 2.0) -> torch.Tensor:
        """将TSP的路径长度转换为GFlowNet可用的正值奖励
        
        特点：
        1. 在每个TSP问题实例内计算相对奖励
        2. 保持数值稳定性
        3. 适应多起点策略的不同路径长度
        4. 使用相对于问题实例内最优距离的比率计算奖励
        
        Args:
            distances: 路径长度张量，形状为[batch_size, pomo_size]
            alpha: 控制奖励衰减速率的参数，越大对差异越敏感
            base: 指数函数的底数，控制奖励的范围
            
        Returns:
            转换后的正值奖励，形状与输入相同 [batch_size, pomo_size]
        """
            
        # 1. 在每个问题实例内找最短距离 - 确保是在pomo_size维度上找最小值
        min_distances = distances.min(dim=1, keepdim=True)[0]  # [batch_size, 1]
        
        # 2. 明确地广播到每个pomo路径
        batch_size, pomo_size = distances.shape
        relative_distances = distances / min_distances.expand(batch_size, pomo_size)
        
        # 3. 使用指数函数计算奖励
        # 当距离等于最短距离时，relative_distances = 1，得到最高奖励 1.0
        # 当距离越长，relative_distances > 1，奖励迅速降低
        rewards = torch.exp(-alpha * (relative_distances - 1))
        
        # 返回奖励 [batch_size, pomo_size]
        return rewards
    
    def reward(self, final_states_or_tensor):
        """计算终止状态的奖励
        
        Args:
            final_states_or_tensor: 终止状态或路径张量
        """
        # 确保tensor是正确的形状
        if hasattr(final_states_or_tensor, 'tensor'):
            tensor = final_states_or_tensor.tensor
        else:
            tensor = final_states_or_tensor
        
        # 检查并自动调整形状
        if tensor.dim() == 2:
            total_size, problem_size = tensor.shape
            
            # 修复：处理batch_size小于pomo_size的情况
            if total_size < self.pomo_size:
                # 合并所有样本为一个批次的多条路径
                tensor = tensor.unsqueeze(0)  # [1, batch_size, problem_size]
            else:
                # 正常情况：重塑为[batch_size, pomo_size, problem_size]
                batch_size = total_size // self.pomo_size
                tensor = tensor.view(batch_size, self.pomo_size, problem_size)
        
        distances = self._get_travel_distance(tensor)
        rewards = self.convert_tsp_reward(distances)
        return rewards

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
        # 使用当前的batch_size重新生成问题，保持与GFlowNet环境相同的分布
        self.problems = get_random_problems(
            batch_size=self.batch_size,
            problem_size=self.problem_size,
            distribution=self.distribution
        ).to(self.problems.device)
        
        # 更新GFlowNet环境的城市坐标
        self.gfn_env.city_coords = self.problems
        # 同时确保GFlowNet环境也有正确的分布类型
        if not hasattr(self.gfn_env, 'distribution'):
            self.gfn_env.distribution = self.distribution
        
        # 重置状态
        self.selected_count = None
        self.current_node = None
        self.selected_node_list = None
        self.step_state = None
    
    def evaluate(self, model, num_problems=200, test_batch_size = 10):
        """
        评估模型在TSP问题上的性能
        
        Args:
            model: 要评估的模型
            num_problems: 评估问题的数量
            
        Returns:
            float: 平均路径长度
        """
        # 设置模型为评估模式
        model.eval()
        
        # 保存当前的batch_size和pomo_size
        original_batch_size = self.batch_size
        original_pomo_size = self.pomo_size
        
        batches = num_problems // test_batch_size
        
        if batches <= 0:
            batches = 1
            test_batch_size = num_problems
        
        # 评估结果
        total_length = 0.0
        
        with torch.no_grad():
            for i in range(batches):
                remaining = min(test_batch_size, num_problems - i * test_batch_size)
                if remaining <= 0:
                    break
                    
                # 重置环境和生成新问题
                self.batch_size = remaining
                self.problems = self.reset_problems()
                
                # 重置环境状态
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
        
        # 恢复原始设置
        self.batch_size = original_batch_size
        self.pomo_size = original_pomo_size
        
        # 生成新问题，恢复环境状态
        self.problems = self.reset_problems()
        
        # 返回平均长度
        avg_length = total_length / num_problems
        return avg_length 