# 训练入口
import numpy as np
from torch import optim, nn

import Env
import torch
import FedServer_agent
from Splitor import Splitor
from utils_DQN import *
from Splitor_RS_uniform import Splitor_random_uniform_es_only
from Splitor_all_random import Splitor_all_random
from Splitor_RS_GO import Splitor_RS_GO
from Splitor_RS_PPO import Splitor_RS_PPO, PPOAgent
from Splitor_SAC import Splitor_SAC
import random
import time


def test_model(Agent, test_env, test_episodes, init_dist, split_num_list=None):
    total_rewards = []  # 存储每个测试episode的总奖励
    Agent.epsilon = 0  # 禁用探索，确保模型利用已经训练好的策略

    Agent.q_network.eval()

    # 检查init_dist的维度
    if init_dist.ndim == 2:
        for episode in range(test_episodes):
            final_allocation, final_metrics = Agent.infer_task_allocation(test_env, init_dist, max_steps=16)

            # state = test_env.reset(pre_alloc=init_dist, split_num_list=split_num_list, renew=True)  # 初始化环境
            # done = False
            # best_reward = 0
            # GWO_time = test_env._final_time()
            # while not done:
            #     action = Agent.select_action_tau(state, 1, False)
            #     next_state, reward, done = test_env.step(action, done)
            #     state = next_state
                # if np.abs(reward) > best_reward:
                #     best_reward = reward
            # 结束一个episode，计算在该分配下的全局训练时长
            # single_epoch_time = test_env._final_time()
            # usage = env1.cal_usage()

            # print(f"Episode {episode + 1}: Best Reward = {best_reward}")
            # print(f"Episode {episode + 1}:")
            # print(test_env.last_allocation)
            # print(f"Final Time = {single_epoch_time}")
            # print(f"GWO Time = {GWO_time}")
        state = test_env.reset(pre_alloc=init_dist, split_num_list=split_num_list, renew=True)  # 初始化环境
        done = False
        best_reward = 0
        GWO_time = test_env.get_all_time_new(init_dist)
        print(f"GWO alloc:\n{test_env.last_allocation}")
        print(f"GWO Time = {GWO_time}")
    elif init_dist.ndim > 2:
        parallel_time_list = []
        for i in range(len(init_dist)):
            state = test_env.reset(init_dist[i], split_num_list[i], renew=True)  # 初始化环境
            done = False
            best_reward = 0
            total_time = test_env.get_all_time_new(init_dist[i])
            print(f"Final Time = {total_time}")
            parallel_time_list.append(np.max(total_time))
            print(init_dist[i])
        # 计算平均最大时间
        avg_parallel_time = np.mean(parallel_time_list)
        print(f"Average Parallel Time = {avg_parallel_time}")


# 训练过程
def train(Agent, env, num_episodes=3000, gamma=0.99, lr=0.001, epsilon_start=1.0, epsilon_end=0.1,
          epsilon_decay=0.995, batch_size=64, memory_size=1000, pre_alloc=None, split_num_list=None):
    Agent.q_network.train()
    steps = 0

    # 绘制收敛曲线
    loss_list = []
    epo_list = []

    state = env.reset(pre_alloc, split_num_list, renew=True)
    for episode in range(num_episodes):
        state = env.reset(pre_alloc)
        done = False

        while not done:
            action = Agent.select_action_tau(state, steps)
            next_state, reward, done = env.step(action, done)
            # 存储到经验池
            Agent.remember(state, action, reward, next_state, done)
            state = next_state
            steps += 1
            # 经验回放
            if steps >= 500 and Agent.replay_buffer.__len__() >= batch_size and Agent.replay_buffer.is_done_num_enough(
                    batch_size) and steps % 64 == 0:
                loss, epsilon = Agent.update(batch_size)
                print(f"Episode {episode}, Loss: {loss.item()}, Tau: {epsilon}")
                loss_list.append(loss.item())
                epo_list.append(episode)

    return Agent, loss_list, epo_list


if __name__ == '__main__':
    # 一些参数
    num_tasks = 16

    # 创建各个设备，包括ES，Client和FedServer
    # 各个ES和Client
    ES_list = []
    client_list = []

    # ================这一部分是MNIST的数据量设定================
    # scene1
    # client_list.append(Env.Client(1, 42864, 328))
    # client_list.append(Env.Client(2, 35813, 328)) #
    # client_list.append(Env.Client(3, 43798, 281))
    # ES_list.append(Env.ES(11, 621409))
    # ES_list.append(Env.ES(12, 735531))
    # ES_list.append(Env.ES(13, 405849))
    # ES_list.append(Env.ES(14, 460893))
    # ES_list.append(Env.ES(15, 534774))
    # scene2
    # client_list.append(Env.Client(1, 42864, 196))
    # client_list.append(Env.Client(2, 35813, 150))
    # client_list.append(Env.Client(3, 43798, 196))
    # client_list.append(Env.Client(4, 43290, 196))
    # client_list.append(Env.Client(5, 37754, 196))
    # ES_list.append(Env.ES(6, 621409))
    # ES_list.append(Env.ES(7, 735531))
    # ES_list.append(Env.ES(8, 405849))
    # scene3
    client_list.append(Env.Client(1, 42864, 87))
    client_list.append(Env.Client(2, 35813, 89))
    client_list.append(Env.Client(3, 43798, 89))
    client_list.append(Env.Client(4, 43290, 98))
    client_list.append(Env.Client(5, 37754, 98))
    client_list.append(Env.Client(6, 42590, 92))
    client_list.append(Env.Client(7, 38999, 98))
    client_list.append(Env.Client(8, 36477, 87))
    client_list.append(Env.Client(9, 49122, 98))
    client_list.append(Env.Client(10, 33303, 98)) #
    ES_list.append(Env.ES(21, 621409))
    ES_list.append(Env.ES(22, 735531))
    ES_list.append(Env.ES(23, 405849))
    ES_list.append(Env.ES(24, 460893))
    ES_list.append(Env.ES(25, 534774))

    # ================这一半是CIFAR10的数据量设定================
    # scene1
    # client_list.append(Env.Client(1, 42864, 242))
    # client_list.append(Env.Client(2, 35813, 282)) #
    # client_list.append(Env.Client(3, 43798, 256))
    # ES_list.append(Env.ES(11, 621409))
    # ES_list.append(Env.ES(12, 735531))
    # ES_list.append(Env.ES(13, 405849))
    # ES_list.append(Env.ES(14, 460893))
    # ES_list.append(Env.ES(15, 534774))
    # scene2
    # client_list.append(Env.Client(1, 42864, 160))
    # client_list.append(Env.Client(2, 35813, 187))
    # client_list.append(Env.Client(3, 43798, 180))
    # client_list.append(Env.Client(4, 43290, 138))
    # client_list.append(Env.Client(5, 37754, 114))
    # ES_list.append(Env.ES(6, 621409))
    # ES_list.append(Env.ES(7, 735531))
    # ES_list.append(Env.ES(8, 405849))
    # scene3
    # client_list.append(Env.Client(1, 42864, 75))
    # client_list.append(Env.Client(2, 35813, 74))
    # client_list.append(Env.Client(3, 43798, 55))
    # client_list.append(Env.Client(4, 43290, 79))
    # client_list.append(Env.Client(5, 37754, 92))
    # client_list.append(Env.Client(6, 42590, 77))
    # client_list.append(Env.Client(7, 38999, 85))
    # client_list.append(Env.Client(8, 36477, 78))
    # client_list.append(Env.Client(9, 49122, 69))
    # client_list.append(Env.Client(10, 33303, 93)) #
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
    # ================这一半是FMNIST的数据量设定================
    # scene1
    # client_list.append(Env.Client(1, 42864, 311))
    # client_list.append(Env.Client(2, 35813, 288))  #
    # client_list.append(Env.Client(3, 43798, 337))
    # ES_list.append(Env.ES(11, 621409))
    # ES_list.append(Env.ES(12, 735531))
    # ES_list.append(Env.ES(13, 405849))
    # ES_list.append(Env.ES(14, 460893))
    # ES_list.append(Env.ES(15, 534774))
    # scene2
    # client_list.append(Env.Client(1, 42864, 171))
    # client_list.append(Env.Client(2, 35813, 177))
    # client_list.append(Env.Client(3, 43798, 208))
    # client_list.append(Env.Client(4, 43290, 208))
    # client_list.append(Env.Client(5, 37754, 171))
    # ES_list.append(Env.ES(6, 621409))
    # ES_list.append(Env.ES(7, 735531))
    # ES_list.append(Env.ES(8, 405849))
    # scene3
    # client_list.append(Env.Client(1, 42864, 84))
    # client_list.append(Env.Client(2, 35813, 84))
    # client_list.append(Env.Client(3, 43798, 104))
    # client_list.append(Env.Client(4, 43290, 98))
    # client_list.append(Env.Client(5, 37754, 104))
    # client_list.append(Env.Client(6, 42590, 84))
    # client_list.append(Env.Client(7, 38999, 84))
    # client_list.append(Env.Client(8, 36477, 104))
    # client_list.append(Env.Client(9, 49122, 84))
    # client_list.append(Env.Client(10, 33303, 104))  #
    # ES_list.append(Env.ES(21, 621409))
    # ES_list.append(Env.ES(22, 735531))
    # ES_list.append(Env.ES(23, 405849))
    # ES_list.append(Env.ES(24, 460893))
    # ES_list.append(Env.ES(25, 534774))
    # ================这一半是CIFAR100的数据量设定================
    # scene1
    # client_list.append(Env.Client(1, 42864, 243))
    # client_list.append(Env.Client(2, 35813, 264)) #
    # client_list.append(Env.Client(3, 43798, 273))
    # ES_list.append(Env.ES(11, 621409))
    # ES_list.append(Env.ES(12, 735531))
    # ES_list.append(Env.ES(13, 405849))
    # ES_list.append(Env.ES(14, 460893))
    # ES_list.append(Env.ES(15, 534774))
    # scene2
    # client_list.append(Env.Client(1, 42864, 160))
    # client_list.append(Env.Client(2, 35813, 161)) #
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
    # client_list.append(Env.Client(10, 33303, 76)) #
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
    # start_time = time.perf_counter()
    split_num_list, init_dist = splitor.get_split_numlist()
    # end_time = time.perf_counter()
    # print(f"GWO + Greedy Time:{(end_time - start_time) * 1000:.8f} ms")
    split_num_list = split_num_list.astype(int)

    # random Splitor
    # splitor_random = Splitor_all_random(num_tasks, ES_list, client_list, env1)
    splitor_RS_uniform = Splitor_random_uniform_es_only(num_tasks, ES_list, client_list, env1)
    # splitor_randomsplit_greedyoffloading = Splitor_RS_GO(num_tasks, ES_list, client_list, env1)
    # splitor_rs_ppo = Splitor_RS_PPO(num_tasks, ES_list, client_list, env1)
    # splitor_sac = Splitor_SAC(num_tasks, ES_list, client_list, env1)

    path_num_list = []
    init_dist_list = []
    # decision_time_list = []
    # for i in range (1000):
    #     start_time = time.perf_counter()
    #     split_num_list_random, init_dist_random = splitor_random.get_split_numlist()
    #     split_num_list_random, init_dist_random = splitor_RS_uniform.get_split_numlist()
    #     split_num_list_random, init_dist_random = splitor_randomsplit_greedyoffloading.get_split_numlist()
    #     split_num_list_random, init_dist_random = splitor_rs_ppo.get_split_numlist()
    #     split_num_list_random, init_dist_random = splitor_sac.get_split_numlist()
    #
        # end_time = time.perf_counter()
        # decision_time_list.append(end_time - start_time)
        # path_num_list.append(split_num_list_random)
        # init_dist_list.append(init_dist_random)
    # init_dist_list = np.array(init_dist_list)
    # decision_time_list = np.array(decision_time_list)
    # avg_decision_time = np.mean(decision_time_list)
    # print(f"Average Decision Time: {avg_decision_time * 1000:.8f} ms")

    # 全局FS
    FS = FedServer_agent.FedServerAgent(0, len(client_list) * (len(ES_list) + 1),
                                        len(client_list) * ((len(ES_list) + 1) ** 2),
                                        split_num_list,
                                        # path_num_list[0],
                                        len(client_list),
                                        len(ES_list),
                                        env1)
    # FS.q_network.load_state_dict(torch.load("FedServer.pth"))  # todo:这个不开
    # FS.target_network.load_state_dict(FS.q_network.state_dict())  # todo:这个要开
    # 以CIFAR10-LeNet12为例
    # 不切割的task size取21Mb （batchsize=64,60*60*3*64*32）
    # 卷积层计算量为5394Mflops
    # 全连接层计算量大约54.886Mflops
    # 所以计算密度为5394/21=256.2857Mflops/Mb


    # 训练  比较好是1600
    Agent, loss_list, epo_list = train(FS, env1, num_episodes=1200, gamma=0.99, lr=0.001, epsilon_start=1.0,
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
