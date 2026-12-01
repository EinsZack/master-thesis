import numpy as np

class Splitor_RS_GO(object):
    def __init__(self, data_sample, ES_list, Client_list, env):
        self.data_sample = data_sample
        self.ES_list = ES_list
        self.Client_list = Client_list
        self.ES_power_list = np.array([es.MFLOPs for es in self.ES_list])
        self.env = env

    def get_split_numlist(self):
        """
        随机分割+贪婪分配：为每个客户端随机选择分割数量（4、9、16），
        然后按客户端顺序，逐条路径分配给当前负载最小的设备，
        若多个设备负载相同，优先选择算力最大的设备。
        返回：best_distribution_num_list（分割数量列表），best_dist_list（任务分配列表）。
        """
        client_batches = [client.num_batches for client in self.Client_list]
        client_MFLOPs = [client.MFLOPs for client in self.Client_list]
        C = len(self.Client_list)  # 客户端数量
        M = len(self.ES_power_list) + 1  # 设备数量（客户端 + 边缘服务器）
        split_options = [4, 9, 16]  # 可选分割数量
        growth_rate = 1.12  # 冗余计算因子

        # 初始化输出
        best_distribution_num_list = np.zeros(C)
        best_dist_list = []
        now_size = 1.0

        # 为每个客户端进行随机分割和贪婪分配
        for c in range(C):
            # 随机选择分割数量
            n = np.random.choice(split_options)
            best_distribution_num_list[c] = n

            self.env.renew_one_time(c, n)

            # 贪婪分配：逐条路径分配给当前负载最小的设备
            allocation = np.zeros(M, dtype=int)
            powers = np.insert(self.ES_power_list, 0, client_MFLOPs[c])
            for _ in range(n):
                loads = np.zeros(M)
                for i in range(M):
                    temp_allocation = allocation.copy()
                    temp_allocation[i] += 1
                    loads[i] = self.env.get_client_time(temp_allocation, c)
                # 找出最小负载
                min_load = np.min(loads)
                # 收集负载等于 min_load 的设备索引
                min_load_indices = np.where(loads == min_load)[0]
                # 在这些设备中选择算力最大的
                idx = min_load_indices[np.argmax(powers[min_load_indices])]
                allocation[idx] += 1

            # 修正分配（确保总数为 n）
            allocation = self.adjust_allocation(allocation, n, client_MFLOPs[c])
            best_dist_list.append(allocation.tolist())

            # 验证约束
            if sum(allocation) != n:
                raise ValueError(f"Client {c}: Allocation sum {sum(allocation)} does not equal split number {n}")

            now_size *= growth_rate

        return best_distribution_num_list, np.array(best_dist_list)

    def adjust_allocation(self, allocation, n, client_MFLOPs):
        """
        调整分配方案，确保任务总数严格为 n 且为非负整数。
        """
        allocation = np.array(allocation)
        allocation = np.round(allocation).astype(int)
        powers = np.insert(self.ES_power_list, 0, client_MFLOPs)
        current_sum = np.sum(allocation)
        while current_sum != n:
            diff = n - current_sum
            if diff > 0:
                idx = np.argmax(powers)  # 分配给算力最强的设备
                allocation[idx] += 1
            else:
                idx = np.argmax(allocation)  # 从任务最多的设备减少
                allocation[idx] -= 1
            current_sum = np.sum(allocation)
        allocation = np.clip(allocation, 0, n)
        return allocation