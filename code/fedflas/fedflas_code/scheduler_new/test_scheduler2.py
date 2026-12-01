import torch
import numpy as np
import Env
from Splitor import Splitor
from FedServer_agent import FedServerAgent


def test_allocation(env, FS):
    FS.q_network.eval()
    total_rewards = []  # 存储每个测试episode的总奖励
    FS.epsilon = 0  # 禁用探索，确保模型利用已经训练好的策略

    state = env.reset()  # 初始化环境
    done = False
    best_reward = 0
    while not done:
        action = FS.select_action(state)
        next_state, reward, done = env.step(action, done)
        state = next_state
        if np.abs(reward) > best_reward:
            best_reward = reward
    # 结束一个episode，计算在该分配下的全局训练时长
    single_epoch_time = env._final_time()

    print("第二阶段优化后：")
    print(f"Best Reward = {best_reward}")
    print(env.last_allocation)
    print(f"Final Time = {single_epoch_time}")
    # 10轮epoch用时



if __name__ == '__main__':
    # 一些参数
    num_tasks = 16

    # 创建各个设备，包括ES，Client和FedServer
    # 各个ES和Client
    ES_list = []
    client_list = []

    client_list.append(Env.Client(1, 31400, 100))
    client_list.append(Env.Client(2, 36000, 120))
    client_list.append(Env.Client(3, 45000, 70))
    ES_list.append(Env.ES(4, 120000))
    ES_list.append(Env.ES(5, 90000))
    ES_list.append(Env.ES(6, 150000))
    ES_list.append(Env.ES(7, 60000))
    ES_list.append(Env.ES(8, 100000))

    # client_list.append(Env.Client(1, 31400, 100))
    # client_list.append(Env.Client(2, 36000, 120))
    # client_list.append(Env.Client(3, 45000, 80))
    # client_list.append(Env.Client(4, 50400, 160))
    # client_list.append(Env.Client(5, 30000, 90))
    # ES_list.append(Env.ES(6, 150000))
    # ES_list.append(Env.ES(7, 120000))
    # ES_list.append(Env.ES(8, 100000))

    # 创建Splitor，作为第一阶段决定路径切分数量
    splitor = Splitor(num_tasks, ES_list, client_list)
    split_num_list, init_dist = splitor.get_split_numlist()
    split_num_list = split_num_list.astype(int)

    # 全局FS
    FS = FedServerAgent(0, len(client_list) * (len(ES_list) + 1),
                        len(client_list) * ((len(ES_list) + 1) ** 2),
                        split_num_list,
                        len(client_list),
                        len(ES_list)
                        )
    # 根据各个客户端算力，生成Client全连接层推理的时间，这个是固定值
    client_local_time = [54.886 / client.MFLOPs for client in client_list]
    # 根据各个客户端的路径切分数量，计算每个客户端的任务大小
    task_size_list = []
    for num in split_num_list:
        if num == 4:
            task_size_list.append(21 / 4 * 1.12)
        elif num == 9:
            task_size_list.append(21 / 9 * (1.12 ** 2))
        elif num == 16:
            task_size_list.append(21 / 16 * (1.12 ** 3))
    # 创建Env，将设备信息传入给Env
    env1 = Env.TaskAssignmentEnv(split_num_list, ES_list, client_list, 256, task_size_list, client_local_time,
                                 max_steps=num_tasks)

    print("第一阶段决策：")
    print(init_dist)
    init_time = env1.current_state_time(np.array(init_dist))
    print(f"init Time = {init_time}")

    FS.q_network.load_state_dict(torch.load("FedServer.pth"))
    test_allocation(env1, FS)

