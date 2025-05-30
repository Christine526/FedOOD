##########################################################################################
# Machine Environment Config

DEBUG_MODE = False
USE_CUDA = not DEBUG_MODE
CUDA_DEVICE_NUM = 2


##########################################################################################
# Path Config

import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "..")  # for problem_def
sys.path.insert(0, "../..")  # for utils


##########################################################################################
# import

import logging
from utils.utils import create_logger, copy_all_src

from TSPTester import TSPTester as Tester


##########################################################################################
# parameters

env_params = {
    'problem_size': 980,  # wi29的问题规模为29个城市
    'pomo_size': 980,     # 设置为问题规模相同
    'dataset_path': 'datasets/lu980.tsp',  # 数据集路径
    'normalize_dataset': True,  # 是否将坐标归一化到[0,1]范围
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
}

tester_params = {
    'use_cuda': USE_CUDA,
    'cuda_device_num': CUDA_DEVICE_NUM,
    'model_load': {        
        'path': 'result/20240428_190622_train__tsp_n20',  # 预训练模型目录
        'type': 'globalModel',  # 可以是 'globalModel' 或 'checkpoint'
        'epoch': 25,  # 预训练模型的epoch版本
    },
    'test_episodes': 1,  # 针对同一个问题，测试多少次都不会变
    'test_batch_size': 1,  # 批次大小为1
    'augmentation_enable': True,
    'aug_factor': 8,
}
if tester_params['augmentation_enable']:
    tester_params['test_batch_size'] = min(tester_params['test_batch_size'], 1)  # 确保批次大小不超过1

logger_params = {
    'log_file': {
        'desc': 'test__tsp_wi29',
        'filename': 'run_log'
    }
}

##########################################################################################
# main

def main():
    if DEBUG_MODE:
        _set_debug_mode()

    create_logger(**logger_params)
    _print_config()

    # 检查数据集文件是否存在
    dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), env_params['dataset_path'])
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"数据集文件不存在: {dataset_path}")
    
    print(f"使用数据集: {dataset_path}")
    
    tester = Tester(env_params=env_params,
                    model_params=model_params,
                    tester_params=tester_params)

    copy_all_src(tester.result_folder)

    tester.run()


def _set_debug_mode():
    global tester_params
    tester_params['test_episodes'] = 1


def _print_config():
    logger = logging.getLogger('root')
    logger.info('DEBUG_MODE: {}'.format(DEBUG_MODE))
    logger.info('USE_CUDA: {}, CUDA_DEVICE_NUM: {}'.format(USE_CUDA, CUDA_DEVICE_NUM))
    [logger.info(g_key + "{}".format(globals()[g_key])) for g_key in globals().keys() if g_key.endswith('params')]



##########################################################################################

if __name__ == "__main__":
    main() 
