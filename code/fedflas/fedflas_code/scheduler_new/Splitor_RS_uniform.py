import numpy as np

class Splitor_random_uniform_es_only(object):
    def __init__(self, data_sample, ES_list, Client_list, env):
        self.data_sample = data_sample
        self.ES_list = ES_list
        self.Client_list = Client_list
        self.ES_power_list = np.array([es.MFLOPs for es in self.ES_list])
        self.env = env

    def get_split_numlist(self):
        """
        随机分割 + 均匀分配到 ES：为每个客户端随机选择分割数量（4、9、16），并将任务均匀分配到边缘服务器上，不使用客户端本地。

        Returns:
            best_distribution_num_list (np.ndarray): 分割数量列表，形状 [C]
            best_dist_list (np.ndarray): 任务分配列表，形状 [C, M]
        """
        C = len(self.Client_list)            # 客户端数量
        E = len(self.ES_power_list)          # 边缘服务器数量
        M = E + 1                            # 设备总数（client + ES）
        split_options = [4, 9, 16]

        best_distribution_num_list = np.zeros(C)
        best_dist_list = []

        for c in range(C):
            # 1. 随机选择分割数量
            n = np.random.choice(split_options)
            best_distribution_num_list[c] = n

            # 2. 初始化 M 个位置的分配（客户端为 0）
            allocation = np.zeros(M, dtype=int)

            # 3. 将任务均匀分配给 ES（不包括客户端本地）
            base = n // E
            remainder = n % E
            allocation[1:] = base  # ES位置填充 base 个任务
            allocation[1:1+remainder] += 1  # 多出来的补到前 remainder 个 ES

            best_dist_list.append(allocation.tolist())

            # 验证
            assert allocation.sum() == n, f"Client {c}: Allocation sum mismatch"
            assert allocation[0] == 0, f"Client {c}: Should not assign to client"

        return best_distribution_num_list, np.array(best_dist_list)
