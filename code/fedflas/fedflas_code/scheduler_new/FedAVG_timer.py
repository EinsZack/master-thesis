# 训练入口
import numpy as np
from torch import optim, nn

from scheduler_real import Env
import torch
import FedServer_agent
from scheduler_real.Splitor import Splitor
from scheduler_real.utils_DQN import *
from scheduler_real.Splitor_all_random import Splitor_all_random
from scheduler_real.Splitor_RS_GO import Splitor_RS_GO
import random
import time

if __name__ == '__main__':
    # 创建各个设备，包括ES，Client和FedServer
    # 各个ES和Client
    ES_list = []
    client_list = []

    # client_list.append(Env.Client(1, 42864, 100))
    # client_list.append(Env.Client(2, 35813, 120))
    # client_list.append(Env.Client(3, 43798, 90))
    # client_list.append(Env.Client(4, 43290, 110))
    # client_list.append(Env.Client(5, 37754, 100))
    # client_list.append(Env.Client(6, 42590, 90))
    # client_list.append(Env.Client(7, 38999, 110))
    # client_list.append(Env.Client(8, 36477, 100))
    # client_list.append(Env.Client(9, 49122, 90))
    # client_list.append(Env.Client(10, 33303, 100))
    # ES_list.append(Env.ES(11, 621409))
    # ES_list.append(Env.ES(12, 735531))
    # ES_list.append(Env.ES(13, 405849))
    # ES_list.append(Env.ES(14, 460893))
    # ES_list.append(Env.ES(15, 534774))
    # ES_list.append(Env.ES(11, 716509))
    # ES_list.append(Env.ES(11, 510927))
    # ES_list.append(Env.ES(12, 685382))
    # ES_list.append(Env.ES(13, 761315))
    # ES_list.append(Env.ES(14, 408975))
    # ES_list.append(Env.ES(15, 540025))
    # ES_list.append(Env.ES(16, 498810))
    # ES_list.append(Env.ES(16, 513571))
    # ES_list.append(Env.ES(16, 529254))
    # ES_list.append(Env.ES(16, 713150))
    # ES_list.append(Env.ES(16, 691800))

    # 大规模[43105, 36164, 39581, 30950, 35232, 42590, 38999, 36477, 49122, 33303, 42368, 37448, 45141, 40058, 35566, 38935, 43645, 41987, 32186, 35914]
    # client_list.append(Env.Client(1, 43105, 100))
    # client_list.append(Env.Client(2, 36164, 120))
    # client_list.append(Env.Client(3, 39581, 90))
    # client_list.append(Env.Client(4, 30950, 110))
    # client_list.append(Env.Client(5, 35232, 100))
    # client_list.append(Env.Client(6, 42590, 90))
    # client_list.append(Env.Client(7, 38999, 110))
    # client_list.append(Env.Client(8, 36477, 120))
    # client_list.append(Env.Client(9, 49122, 90))
    # client_list.append(Env.Client(10, 33303, 100))
    # client_list.append(Env.Client(11, 42368, 100))
    # client_list.append(Env.Client(12, 37448, 120))
    # client_list.append(Env.Client(13, 45141, 90))
    # client_list.append(Env.Client(14, 40058, 110))
    # client_list.append(Env.Client(15, 35566, 100))
    # client_list.append(Env.Client(16, 38935, 90))
    # client_list.append(Env.Client(17, 43645, 100))
    # client_list.append(Env.Client(18, 41987, 90))
    # client_list.append(Env.Client(19, 32186, 110))
    # client_list.append(Env.Client(20, 35914, 120))

    # ================这一半是CIFAR100的数据量设定================
    # scene1
    client_list.append(Env.Client(1, 42864, 243))
    client_list.append(Env.Client(2, 35813, 264))
    client_list.append(Env.Client(3, 43798, 273))
    ES_list.append(Env.ES(11, 621409))
    ES_list.append(Env.ES(12, 735531))
    ES_list.append(Env.ES(13, 405849))
    ES_list.append(Env.ES(14, 460893))
    ES_list.append(Env.ES(15, 534774))
    # scene2
    # client_list.append(Env.Client(1, 42864, 160))
    # client_list.append(Env.Client(2, 35813, 161))
    # client_list.append(Env.Client(3, 43798, 140))
    # client_list.append(Env.Client(4, 43290, 155))
    # client_list.append(Env.Client(5, 37754, 165))
    # ES_list.append(Env.ES(6, 621409))
    # ES_list.append(Env.ES(7, 735531))
    # ES_list.append(Env.ES(8, 405849))
    # scene3
    # client_list.append(Env.Client(1, 42864, 74))
    # client_list.append(Env.Client(2, 35813, 76))
    # client_list.append(Env.Client(3, 43798, 78))
    # client_list.append(Env.Client(4, 43290, 78))
    # client_list.append(Env.Client(5, 37754, 80))
    # client_list.append(Env.Client(6, 42590, 71))
    # client_list.append(Env.Client(7, 38999, 79))
    # client_list.append(Env.Client(8, 36477, 82))
    # client_list.append(Env.Client(9, 49122, 82))
    # client_list.append(Env.Client(10, 33303, 76))
    # ES_list.append(Env.ES(21, 621409))
    # ES_list.append(Env.ES(22, 735531))
    # ES_list.append(Env.ES(23, 405849))
    # ES_list.append(Env.ES(24, 460893))
    # ES_list.append(Env.ES(25, 534774))
    # ES_list.append(Env.ES(26, 716509))
    # ES_list.append(Env.ES(27, 510927))
    # ES_list.append(Env.ES(28, 685382))
    # ES_list.append(Env.ES(29, 761315))
    # ES_list.append(Env.ES(30, 408975))


    # 创建Env，将设备信息传入给Env
    env1 = Env.TaskAssignmentEnv(ES_list, client_list)

    # 创建Splitor，作为第一阶段决定路径切分数量
    splitor = Splitor(ES_list, client_list, env1)
    start_time = time.perf_counter()
    split_num_list, init_dist = splitor.get_split_numlist()
    end_time = time.perf_counter()
    print(f"GWO + Greedy Time:{(end_time - start_time) * 1000:.8f} ms")
    split_num_list = split_num_list.astype(int)

    # random Splitor
    # splitor_random = Splitor_all_random(num_tasks, ES_list, client_list)
    # splitor_randomsplit_greedyoffloading = Splitor_RS_GO(num_tasks, ES_list, client_list)
    # path_num_list = []
    # init_dist_list = []
    # decision_time_list = []
    # for i in range (1000):
    #     start_time = time.perf_counter()
    #     split_num_list_random, init_dist_random = splitor_randomsplit_greedyoffloading.get_split_numlist()
    #     end_time = time.perf_counter()
    #     decision_time_list.append(end_time - start_time)
    #     path_num_list.append(split_num_list_random)
    #     init_dist_list.append(init_dist_random)
    # init_dist_list = np.array(init_dist_list)
    # decision_time_list = np.array(decision_time_list)
    # avg_decision_time = np.mean(decision_time_list)
    # print(f"Average Decision Time: {avg_decision_time * 1000:.8f} ms")

    # 全局FS
    FS = FedServer_agent.FedServerAgent(0, len(client_list) * (len(ES_list) + 1),
                                        len(client_list) * ((len(ES_list) + 1) ** 2),
                                        split_num_list,
                                        len(client_list),
                                        len(ES_list),
                                        env1)
    # FS.q_network.load_state_dict(torch.load("FedServer.pth"))
    FS.target_network.load_state_dict(FS.q_network.state_dict())
    # 以CIFAR10-LeNet12为例
    # 不切割的task size取21Mb （batchsize=64,60*60*3*64*32）
    # 卷积层计算量为5394Mflops
    # 全连接层计算量大约54.886Mflops
    # 所以计算密度为5394/21=256.2857Mflops/Mb


    # 创建DQN
    # 训练
    Agent, loss_list, epo_list = train(FS, env1, num_episodes=1600, gamma=0.99, lr=0.001, epsilon_start=1.0,
                                       epsilon_end=0.1,
                                       epsilon_decay=0.995, batch_size=64, memory_size=1000,
                                       pre_alloc=init_dist, split_num_list=split_num_list)

    # torch.save(FS.q_network.state_dict(), 'FedServer.pth')

    # 测试
    test_model(FS, env1, 10, init_dist, split_num_list=split_num_list)
    # test_model(FS, env1, 10, init_dist_list, split_num_list=path_num_list)

    # 绘制收敛曲线
    # import matplotlib.pyplot as plt
    #
    # plt.plot(epo_list, loss_list)
    # plt.show()
