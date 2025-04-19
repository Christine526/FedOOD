"""
用于在main.py中调用,训练结束后自动绘制所有epoch的数据图
"""
import matplotlib.pyplot as plt
import re
import numpy as np

import os
import sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "..")  # for problem_def
sys.path.insert(0, "../..")  # for utils
from utils.utils import *


# 解析日志文件以获取数据
def parse_log_data(log_file):
    data = {}
    current_client = ''  # 当前正在处理的客户端
    current_epoch = None  # 当前处理的epoch
    with open(log_file, 'r') as file:
        lines = file.readlines()
        for i, line in enumerate(lines):
            client_match = re.search(r'\*\*\* (Client\d+):(\w+) Start Training with GFlowNet \*\*\*', line)
            if client_match:
                current_client = client_match.group(1)
                client_type = client_match.group(2)
                if current_client not in data:
                    data[current_client] = {'type': client_type, 'score': [], 'loss': [], 'epoch': []}
                current_epoch = None  # 重置epoch

            # 检测当前处理的epoch
            epoch_match = re.search(r'Epoch\s+(\d+)', line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))

            # 检测train_score_list和train_loss_list的行
            score_match = re.search(r'train_mean_length_list = \[([\d\.,\s\-]+)\]', line)
            if score_match and current_client:
                scores = [float(x) for x in score_match.group(1).split(',')]
                # 只有当当前没有数据，或者新数据更多时才替换
                if not data[current_client]['score'] or len(scores) > len(data[current_client]['score']):
                    data[current_client]['score'] = scores
                    data[current_client]['epoch'] = list(range(1, len(scores) + 1))

            loss_match = re.search(r'train_loss_list = \[([\d\.,\s\-]+)\]', line)
            if loss_match and current_client:
                losses = [float(x) for x in loss_match.group(1).split(',')]
                # 只有当当前没有数据，或者新数据更多时才替换
                if not data[current_client]['loss'] or len(losses) > len(data[current_client]['loss']):
                    data[current_client]['loss'] = losses

            # 检测每个epoch的最佳批次平均长度
            # 注意：支持两种日志格式，旧的和新的
            best_batch_match = re.search(r'(Saved best model|Found best batch in this epoch) with average length ([\d\.]+)', line)
            if best_batch_match and current_client and current_epoch is not None:
                best_avg_length = float(best_batch_match.group(2))
                
                # 检查是否已经存在这个epoch的数据
                existing_indices = [i for i, e in enumerate(data[current_client]['epoch']) if e == current_epoch]
                if existing_indices:
                    # 如果存在，更新数据
                    data[current_client]['score'][existing_indices[0]] = best_avg_length
                else:
                    # 如果不存在，添加新数据
                    if current_epoch <= len(data[current_client]['score']):
                        # 如果epoch在已有列表范围内，更新相应位置
                        data[current_client]['score'][current_epoch - 1] = best_avg_length
                    else:
                        # 否则追加
                        data[current_client]['epoch'].append(current_epoch)
                        data[current_client]['score'].append(best_avg_length)
                
            # 检测每个epoch的损失记录
            loss_epoch_match = re.search(r'Epoch\s+\d+.*Loss: ([\d\.]+)', line)
            if loss_epoch_match and current_client and current_epoch is not None and "train_loss_list" not in line:
                loss_val = float(loss_epoch_match.group(1))
                
                # 检查是否在已有范围内
                if current_epoch <= len(data[current_client]['loss']):
                    # 更新相应位置
                    data[current_client]['loss'][current_epoch - 1] = loss_val
                else:
                    # 追加
                    data[current_client]['loss'].append(loss_val)

    # 确保数据一致性
    for client in data:
        # 确保score和loss长度一致
        while len(data[client]['score']) < len(data[client]['loss']):
            data[client]['score'].append(data[client]['score'][-1] if data[client]['score'] else 0)
        while len(data[client]['loss']) < len(data[client]['score']):
            data[client]['loss'].append(data[client]['loss'][-1] if data[client]['loss'] else 0)
        
        # 确保epoch正确
        data[client]['epoch'] = list(range(1, len(data[client]['score']) + 1))

    # 调试输出
    logger = logging.getLogger('root')
    for client, values in data.items():
        logger.info(f"Parsed data for {client}: {len(values['epoch'])} epochs, {len(values['score'])} scores, {len(values['loss'])} losses")
        if values['epoch']:
            logger.info(f"Epoch range: {min(values['epoch'])} - {max(values['epoch'])}")

    return data


def find_epoch_from_context(file, line):
    """从上下文中找到对应的epoch编号"""
    # 这个实现可能需要根据日志格式调整
    # 先尝试在当前行查找epoch
    epoch_match = re.search(r'Epoch\s+(\d+)', line)
    if epoch_match:
        return int(epoch_match.group(1))
    
    # 如果当前行没有，可以在前面几行查找最近的epoch
    return None


# 绘图函数
def plot_scores_and_losses(client_data, result_folder, num_rounds=25):
    client_num = 0
    for client, values in client_data.items():
        client_num += 1

        # 确保有有效的数据可绘制
        logger = logging.getLogger('root')
        if not values['score']:
            logger.info(f"Skipping {client} due to empty score data.")
            continue
            
        # 如果没有损失数据，创建虚拟数据以保持绘图的一致性
        if not values['loss'] and values['score']:
            logger.info(f"No loss data for {client}, using dummy data.")
            values['loss'] = [0.0] * len(values['score'])
        
        # 对数据进行排序并清理
        clean_data = []
        for idx, (ep, score, loss) in enumerate(zip(values['epoch'], values['score'], values['loss'])):
            if not (isinstance(score, (int, float)) and isinstance(loss, (int, float))):
                logger.info(f"Skipping invalid data at index {idx}: epoch={ep}, score={score}, loss={loss}")
                continue
            clean_data.append((ep, score, loss))
        
        if not clean_data:
            logger.info(f"No valid data points for {client} after cleaning.")
            continue
            
        sorted_data = sorted(clean_data)
        values['epoch'], values['score'], values['loss'] = zip(*sorted_data)
        
        # 记录绘图的数据状态
        logger.info(f"Plotting {client} with {len(values['epoch'])} data points.")
        logger.info(f"Score range: {min(values['score']):.4f} - {max(values['score']):.4f}")
        logger.info(f"Loss range: {min(values['loss']):.4f} - {max(values['loss']):.4f}")
        
        # 创建与示例图像类似的图表
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
        
        # 将epoch转换为federated learning context下的epoch (epoch * num_rounds)
        # 这样横轴代表全局通信轮次中的epoch
        fed_epochs = np.array(values['epoch']) * num_rounds
        
        # 绘制 Length 图 (上图) - 显示每个epoch的最佳批次平均长度
        ax1.plot(fed_epochs, values['score'], 'o-', color='#1f77b4', linewidth=1.5, markersize=4)
        ax1.set_ylabel('Best Batch Average Length')
        ax1.set_title(f"{values['type']} Circuit Best Length Per Epoch")
        ax1.grid(True, linestyle='--', alpha=0.7)
        
        # 绘制 Loss 图 (下图)
        ax2.plot(fed_epochs, values['loss'], 'o-', color='#d62728', linewidth=1.5, markersize=4)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.grid(True, linestyle='--', alpha=0.7)
        
        # 添加x轴标签说明
        fig.text(0.5, 0.01, 'Epoch (Federated Learning: epoch × num_rounds)', ha='center', fontsize=10)
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图像
        image_prefix = os.path.join(result_folder, f'client_{client_num}')
        os.makedirs(image_prefix, exist_ok=True)
        plt.savefig(f'{image_prefix}/training_plot.png')
        plt.close()

        # 记录日志
        logger.info(f"Created training plot for {client} in {image_prefix}/training_plot.png")


#手动针对某run_log文件进行绘图
# result_folder = '/home/zhouzhiyan-uestc/workspace/POMO/NEW_py_ver/TSP/FedPOMO/result/20240408_083242_train__tsp_n20'
# run_log_path = '{}/run_log'.format(result_folder)
# client_data = parse_log_data(run_log_path)
# plot_scores_and_losses(client_data, result_folder)
