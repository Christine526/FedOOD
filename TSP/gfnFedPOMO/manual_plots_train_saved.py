"""
手动绘制训练过程中产生的图表，基于plots_train_saved.py
"""
import os
import matplotlib.pyplot as plt
import logging
import re
import numpy as np
import sys

# 添加必要的路径
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "..")  # for problem_def
sys.path.insert(0, "../..")  # for utils
from utils.utils import *

def setup_logger():
    """设置日志记录器"""
    logger = logging.getLogger('root')
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        
        # 创建控制台处理器
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        
        # 创建格式化器
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        
        # 添加处理器到日志记录器
        logger.addHandler(handler)
    
    return logger

# 解析日志文件以获取数据
def parse_log_data(log_file):
    data = {}
    current_client = ''  # 当前正在处理的客户端
    current_epoch = None  # 当前处理的epoch
    current_round = None  # 当前处理的通信轮次
    
    with open(log_file, 'r') as file:
        lines = file.readlines()
        for i, line in enumerate(lines):
            # 检测当前通信轮次
            round_match = re.search(r'=================== Communicate Round (\d+) ========================', line)
            if round_match:
                current_round = int(round_match.group(1))
                
            client_match = re.search(r'\*\*\* (Client\d+):(\w+) Start Training with GFlowNet \*\*\*', line)
            if client_match:
                current_client = client_match.group(1)
                client_type = client_match.group(2)
                if current_client not in data:
                    data[current_client] = {'type': client_type, 'rounds': [], 'epochs': [], 'scores': [], 'losses': []}
                current_epoch = None  # 重置epoch
            
            # 检测client标识的行
            client_id_match = re.search(r'Client (\d+) logZ after training', line)
            if client_id_match:
                client_id = int(client_id_match.group(1))
                current_client = f'Client{client_id}'
                if current_client not in data:
                    data[current_client] = {'type': 'Unknown', 'rounds': [], 'epochs': [], 'scores': [], 'losses': []}

            # 检测当前处理的epoch
            epoch_match = re.search(r'Epoch\s+(\d+)', line)
            if epoch_match and "Epoch range" not in line:
                current_epoch = int(epoch_match.group(1))

            # 检测每个epoch的最佳批次平均长度和损失
            result_match = re.search(r'Epoch\s+(\d+): Train \(100%\)\s+Avg Length: ([\d\.]+), Best Length: ([\d\.]+), Std: ([\d\.]+),\s+Loss: ([\d\.]+)', line)
            if result_match and current_client and current_round is not None:
                epoch = int(result_match.group(1))
                avg_length = float(result_match.group(2))
                loss = float(result_match.group(5))
                
                # 添加这条数据到客户端记录中
                data[current_client]['rounds'].append(current_round)
                data[current_client]['epochs'].append(epoch)
                data[current_client]['scores'].append(avg_length)
                data[current_client]['losses'].append(loss)

    # 调试输出
    logger = logging.getLogger('root')
    for client, values in data.items():
        if values['rounds']:
            logger.info(f"Parsed data for {client}: {len(values['rounds'])} total data points")
            logger.info(f"Round range: {min(values['rounds'])} - {max(values['rounds'])}")
            logger.info(f"Epoch range: {min(values['epochs'])} - {max(values['epochs'])}")
            logger.info(f"Score range: {min(values['scores']):.4f} - {max(values['scores']):.4f}")
            logger.info(f"Loss range: {min(values['losses']):.4f} - {max(values['losses']):.4f}")
        else:
            logger.info(f"No data parsed for {client}")

    return data


# 绘图函数
def plot_scores_and_losses(client_data, result_folder, num_rounds=25):
    client_num = 0
    for client, values in client_data.items():
        client_num += 1
        logger = logging.getLogger('root')
        
        # 检查是否有有效的数据可绘制
        if not values['scores'] or not values['losses']:
            logger.info(f"Skipping {client} due to empty score or loss data.")
            continue
        
        # 确保数据类型正确并创建有序的数据
        clean_data = []
        
        for idx, (round_num, epoch, score, loss) in enumerate(zip(
                values['rounds'], values['epochs'], values['scores'], values['losses'])):
            try:
                round_val = int(round_num)
                epoch_val = int(epoch)
                score_val = float(score)
                loss_val = float(loss)
                
                # 全局序列号 = (round - 1) * epochs_per_round + (epoch - 1)
                # 例如: round 1, epoch 1 -> 0
                #       round 1, epoch 2 -> 1
                #       round 2, epoch 1 -> 2
                #       round 2, epoch 2 -> 3
                epochs_per_round = max(set(values['epochs']))
                global_idx = (round_val - 1) * epochs_per_round + epoch_val
                
                clean_data.append((global_idx, score_val, loss_val, f"R{round_val}E{epoch_val}"))
            except (ValueError, TypeError):
                logger.info(f"Skipping invalid data at index {idx}")
                continue
        
        if not clean_data:
            logger.info(f"No valid data points for {client} after cleaning.")
            continue
        
        # 按全局序列号排序
        clean_data.sort(key=lambda x: x[0])
        
        # 解包排序后的数据
        global_indices = [item[0] for item in clean_data]
        scores = [item[1] for item in clean_data]
        losses = [item[2] for item in clean_data]
        labels = [item[3] for item in clean_data]
        
        # 记录绘图的数据状态
        logger.info(f"Plotting {client} with {len(clean_data)} data points.")
        logger.info(f"Score range: {min(scores):.4f} - {max(scores):.4f}")
        logger.info(f"Loss range: {min(losses):.4f} - {max(losses):.4f}")
        
        # 如果loss值过大，使用log scale
        use_log_scale = max(losses) > 100
        
        # 创建图表
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
        
        # 绘制 Length 图 (上图)
        ax1.plot(global_indices, scores, 'o-', color='#1f77b4', linewidth=1.5, markersize=4)
        ax1.set_ylabel('Mean Length')
        ax1.set_title(f"{client} Circuit Mean Length Across All Rounds and Epochs")
        ax1.grid(True, linestyle='--', alpha=0.7)
        
        # 添加垂直线分隔不同的轮次
        round_start_indices = []
        current_round = 1
        for i, (idx, _, _, label) in enumerate(clean_data):
            round_num = int(label.split('E')[0][1:])
            if round_num > current_round:
                current_round = round_num
                round_start_indices.append(i)
        
        for idx in round_start_indices:
            pos = global_indices[idx]
            ax1.axvline(x=pos, color='gray', linestyle='--', alpha=0.5)
            ax2.axvline(x=pos, color='gray', linestyle='--', alpha=0.5)
        
        # 绘制 Loss 图 (下图)
        ax2.plot(global_indices, losses, 'o-', color='#d62728', linewidth=1.5, markersize=4)
        if use_log_scale:
            ax2.set_yscale('log')
        ax2.set_xlabel('Global Training Step')
        ax2.set_ylabel('Loss')
        ax2.grid(True, linestyle='--', alpha=0.7)
        
        # 设置X轴刻度和标签
        # 每个全局步骤显示轮次和epoch
        ax2.set_xticks(global_indices[::max(1, len(global_indices)//20)])  # 每20个点标一个刻度
        ax2.set_xticklabels([labels[i] for i in range(0, len(labels), max(1, len(labels)//20))], rotation=45, ha='right')
        plt.setp(ax2.xaxis.get_majorticklabels(), fontsize=8)
        
        # 添加x轴标签说明
        fig.text(0.5, 0.01, 'Global Training Step (R: Round, E: Epoch)', ha='center', fontsize=10)
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图像
        client_dir = os.path.join(result_folder, f'client_{client_num}')
        os.makedirs(client_dir, exist_ok=True)
        plt.savefig(os.path.join(client_dir, 'training_plot.png'))
        plt.close()

        # 记录日志
        logger.info(f"Created training plot for {client} in {client_dir}/training_plot.png")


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


def main():
    # 设置日志
    logger = setup_logger()
    logger.info("Starting manual plot generation...")
    
    # 定义结果文件夹和日志文件路径
    result_folder = '/home/zhouzhiyan-uestc/workspace/FedOOD/TSP/gfnFedPOMO/result/20250421_022901_train_gfn_tsp_n20'
    run_log_path = os.path.join(result_folder, 'run_log')
    
    # 检查文件是否存在
    if not os.path.exists(run_log_path):
        logger.error(f"Run log file not found at {run_log_path}")
        return
    
    # 解析日志数据
    client_data = parse_log_data(run_log_path)
    
    # 绘制客户端的得分和损失
    logger.info("Generating client training plots...")
    plot_scores_and_losses(client_data, result_folder)
    
    # 绘制logZ值的变化
    logz_file = os.path.join(result_folder, 'logZ_values.txt')
    if os.path.exists(logz_file):
        logger.info("Generating logZ evolution plot...")
        plot_logz_values(logz_file, result_folder)
    else:
        logger.warning(f"logZ file not found at {logz_file}")
    
    logger.info("Plot generation completed.")


if __name__ == '__main__':
    main()