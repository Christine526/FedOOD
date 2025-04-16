from typing import Tuple, Optional
import torch
from gfn.env import DiscreteEnv
from gfn.states import DiscreteStates
from gfn.actions import Actions

class TSPStates(DiscreteStates):
    """TSP问题的状态表示
    
    状态表示为长度为problem_size的路径张量，其中：
    - 路径中的值表示访问的城市ID
    - -1表示尚未访问的位置
    - 例如：[3, 1, 5, -1, -1]表示已访问城市3,1,5，还有两个城市未访问
    """
    state_shape = None  # 将在make_states_class中被设置
    
    def __init__(self, tensor: torch.Tensor):
        super().__init__(tensor)  # shape: [batch_size, problem_size]
        
    def is_terminal(self) -> torch.BoolTensor:
        """判断状态是否为终止状态（所有城市都被访问）"""
        return (self.tensor >= 0).all(dim=-1)
    
    def get_visited_mask(self) -> torch.BoolTensor:
        """获取每个状态中已访问城市的掩码"""
        batch_size, problem_size = self.tensor.shape
        
        # 创建一个所有城市的掩码矩阵
        all_cities_mask = torch.zeros((batch_size, problem_size), 
                                     dtype=torch.bool, 
                                     device=self.tensor.device)
        
        # 标记已访问的城市
        for i in range(batch_size):
            visited = self.tensor[i][self.tensor[i] >= 0]
            if len(visited) > 0:  # 确保有已访问的城市
                all_cities_mask[i, visited] = True
                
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
        
        # 初始状态：全部为-1的张量，表示所有城市都未访问
        s0 = torch.full((problem_size,), fill_value=-1, dtype=torch.long, device=device)
        
        # 终止状态：一个特殊值表示完成的路径（实际上不会使用）
        sf = torch.full((problem_size,), fill_value=-2, dtype=torch.long, device=device)
        
        # 设置城市坐标
        if city_coords is not None:
            if city_coords.dim() == 3:  # [batch_size, problem_size, 2]
                self.city_coords = city_coords.to(device)
                self.batch_size = city_coords.shape[0]
            else:  # [problem_size, 2]
                self.city_coords = city_coords.unsqueeze(0).to(device)
                self.batch_size = 1
        else:
            # 生成batch_size个问题实例
            from TSProblemDef import get_random_problems
            problems = get_random_problems(batch_size, problem_size, distribution=distribution)
            self.city_coords = problems.to(device)
            self.batch_size = batch_size
            
        # 记录环境设备
        self._device = device
            
        # 初始化父类
        super().__init__(
            n_actions=problem_size,  # 动作数 = 城市数量
            s0=s0,
            state_shape=(problem_size,),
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
        batch_size = states.batch_shape[0]
        
        # 安全获取设备
        device = states.tensor.device if hasattr(states, 'tensor') and isinstance(states.tensor, torch.Tensor) else torch.device('cpu')

        # 初始化前向和后向掩码
        forward_masks = torch.ones((batch_size, self.n_actions), 
                                  dtype=torch.bool, 
                                  device=device)
        backward_masks = torch.zeros((batch_size, self.n_actions), 
                                    dtype=torch.bool, 
                                    device=device)
        
        # 获取已访问城市的掩码
        visited_mask = states.get_visited_mask()
        
        # 前向掩码：已访问城市不能再次访问，未访问城市可以访问
        forward_masks[visited_mask] = False
        
        # 对于每个样本，计算后向掩码
        for i in range(batch_size):
            # 获取当前位置
            curr_pos = states.get_current_position()[i].item()
            
            # 如果curr_pos > 0，说明可以回退到前一个城市
            if curr_pos > 0:
                # 获取该位置的城市ID
                prev_city = states.tensor[i, curr_pos-1].item()
                # 允许回退到该城市
                backward_masks[i, prev_city] = True
        
        # 设置掩码到状态对象
        states.forward_masks = forward_masks
        states.backward_masks = backward_masks
        
        # 允许在终止状态下exit
        states.set_exit_masks(states.is_terminal(), allow_exit=True)
    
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
    
    def reward(self, final_states: TSPStates) -> torch.Tensor:
        """计算终止状态的奖励
        
        奖励是路径总长度的负值
        
        Args:
            final_states: 终止状态
            
        Returns:
            奖励张量
        """
        # 计算路径长度
        travel_distances = self._get_travel_distance(final_states.tensor)
        
        # 返回负距离作为奖励（最小化距离等于最大化奖励）
        return -travel_distances
    
    def log_reward(self, final_states: TSPStates) -> torch.Tensor:
        """计算终止状态的对数奖励
        
        Args:
            final_states: 终止状态
            
        Returns:
            对数奖励张量
        """
        # 获取基础奖励
        rewards = self.reward(final_states)
        
        # 所有奖励都是负值，所以取相反数再取对数，然后再取相反数
        log_rewards = -torch.log(-rewards)
        
        return log_rewards
    
    def _get_travel_distance(self, tours: torch.Tensor) -> torch.Tensor:
        """计算路径的总长度
        
        Args:
            tours: 路径张量，形状为[batch_size, problem_size]
            
        Returns:
            路径长度张量，形状为[batch_size]
        """
        batch_size = tours.shape[0]
        
        # 获取按照路径顺序排列的城市坐标
        coords_batch = torch.zeros((batch_size, self.problem_size, 2), device=tours.device)
        for i in range(batch_size):
            coords_batch[i] = self.city_coords[tours[i]]
            
        # 计算相邻城市间的距离
        dists = torch.norm(coords_batch[:, 1:] - coords_batch[:, :-1], p=2, dim=2)
        
        # 计算从最后一个城市回到第一个城市的距离
        loop_dists = torch.norm(coords_batch[:, 0] - coords_batch[:, -1], p=2, dim=1)
        
        # 返回总距离
        return dists.sum(dim=1) + loop_dists

class TSPEnvAdapter:
    """适配器类，使TSPGFlowNetEnv兼容原始FedPOMO接口"""
    
    def __init__(self, gfn_env):
        self.gfn_env = gfn_env
        self.problem_size = gfn_env.problem_size
        self.pomo_size = gfn_env.pomo_size
        self.batch_size = gfn_env.batch_size
        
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
        """加载问题实例"""
        if aug_factor > 1:
            if aug_factor == 8:
                from TSProblemDef import augment_xy_data_by_8_fold
                self.problems = augment_xy_data_by_8_fold(self.problems)
                self.batch_size = batch_size * 8
            else:
                raise NotImplementedError
        else:
            self.batch_size = batch_size
            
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
            reward = -self._get_travel_distance()
        else:
            reward = None
            
        return self.step_state, reward, done
    
    def _get_travel_distance(self):
        """计算旅行距离"""
        gathering_index = self.selected_node_list.unsqueeze(3).expand(
            self.batch_size, -1, self.problem_size, 2
        )
        seq_expanded = self.problems[:, None, :, :].expand(
            self.batch_size, self.pomo_size, self.problem_size, 2
        )
        
        ordered_seq = seq_expanded.gather(dim=2, index=gathering_index)
        rolled_seq = ordered_seq.roll(dims=2, shifts=-1)
        segment_lengths = ((ordered_seq-rolled_seq)**2).sum(3).sqrt()
        
        return segment_lengths.sum(2)