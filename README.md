# FedOOD
python==3.10.4
pytz
torch==2.6.0

main.py的逻辑适用于训练不同节点的任务，之所以区分train_n20.py、train_n50.py、train_n100.py是因为不同节点的任务的参数设置不同，但是训练算法本身均和main.py一致，在实际训练时，命令行直接运行train_n20.py或其他即可。