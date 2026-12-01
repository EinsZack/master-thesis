import numpy as np

class Splitor_all_random(object):
    def __init__(self, data_sample, ES_list, Client_list, env):
        self.data_sample = data_sample
        self.ES_list = ES_list
        self.Client_list = Client_list
        self.ES_power_list = np.array([es.MFLOPs for es in self.ES_list])
        self.env = env

    def get_split_numlist(self):
        """
        随机分割+随机分配：为每个客户端随机选择分割数量（4、9、16），并随机分配任务到客户端和边缘服务器，
        确保任务总数等于分割数量，保持均匀随机性。

        Returns:
            best_distribution_num_list (np.ndarray): 分割数量列表，形状 [C]
            best_dist_list (np.ndarray): 任务分配列表，形状 [C, M]
        """
        client_batches = [client.num_batches for client in self.Client_list]
        C = len(self.Client_list)  # 客户端数量
        M = len(self.ES_power_list) + 1  # 设备数量（客户端 + 边缘服务器）
        split_options = [4, 9, 16]  # 可选分割数量

        # 初始化输出
        best_distribution_num_list = np.zeros(C)
        best_dist_list = []

        # 为每个客户端随机选择分割数量和任务分配
        for c in range(C):
            # 随机选择分割数量
            n = np.random.choice(split_options)
            best_distribution_num_list[c] = n

            # 随机分配任务，确保总和为 n
            probs = np.ones(M) / M  # 均匀概率
            allocation = np.random.multinomial(n, probs)  # 生成 M 个非负整数，总和为 n
            best_dist_list.append(allocation.tolist())

            # 验证分配
            if sum(allocation) != n:
                raise ValueError(f"Client {c}: Allocation sum {sum(allocation)} does not equal split number {n}")
            if len(allocation) != M:
                raise ValueError(f"Client {c}: Allocation length {len(allocation)} does not match M={M}")

        return best_distribution_num_list, np.array(best_dist_list)