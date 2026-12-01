def _calculate_makespan(self):
    # 由于真实的全局时延时分阶段计算的，这里需要读取当前的分配矩阵，计算每个客户端的时间开销，再取最大值
    # 注意，这里不能用当前的计算量除以处理速度来估算，因为ES会同时处理其他客户端的任务，所以必须统一时间
    # 需要先获取ES在各个阶段的总计算负载
    client_time_list = []
    client_comp1_list = []
    client_comp4_list = []
    es_comp1_loads = np.zeros(self.M, dtype=np.float32)
    es_comp4_loads = np.zeros(self.M, dtype=np.float32)

    # 在计算ES的计算负载时，要把所有client卸载的路径都加和考虑进去，所以要先算出ES的总计算负载，最后再把各个client的本地负载拼上去
    for client_id, s in enumerate(self.split_num_list):
        comp1 = self.database.get_compsize((s, 0), self.model_type)
        es_comp1_loads = es_comp1_loads + comp1 * self.allocation[client_id, 1:]  # ES部分的计算负载
        # 将es_comp1_loads前面拼接一个client_comp1，得到当前client的comp1负载
        comp4 = self.database.get_compsize((s, 3), self.model_type)
        es_comp4_loads = es_comp4_loads + comp4 * self.allocation[client_id, 1:]  # ES部分的计算负载
    # 拼接client的负载
    for client_id, s in enumerate(self.split_num_list):
        comp1 = self.database.get_compsize((s, 0), self.model_type)
        client_comp1_loads = self.allocation[client_id, 0] * comp1
        full_comp1_loads = np.concatenate(([client_comp1_loads], es_comp1_loads))
        client_comp1_list.append(full_comp1_loads)
        comp4 = self.database.get_compsize((s, 3), self.model_type)
        client_comp4_loads = self.allocation[client_id, 0] * comp4
        full_comp4_loads = np.concatenate(([client_comp4_loads], es_comp4_loads))
        client_comp4_list.append(full_comp4_loads)

    for client_id, s in enumerate(self.split_num_list):
        client_dist = self.allocation[client_id]
        b = self.batches_list[client_id]
        # phase1
        # 传输量包括来回
        trans1 = self.database.get_transsize((s, 0), self.model_type) + self.database.get_transsize((s, 1),
                                                                                                    self.model_type)
        comp_loads_1 = client_comp1_list[client_id]
        # trans_loads_1 = trans1 * client_dist  # 由于异步传输，这里只计算一次即可
        # 由于异步传输，这里多条路径也只有一次传输，所以使用client_dist生成掩码，再乘trans1
        trans_mask1 = np.where(client_dist > 0, 1.0, 0.0)
        trans_loads_1 = trans1 * trans_mask1
        trans_loads_1[0] = 0.0  # 本地设备不计算传输
        time_phase1 = (comp_loads_1 / self.devices_speed_matrix[client_id]) + (
                trans_loads_1 / self.bandwidth_matrix[client_id])
        time_phase1 = np.max(time_phase1)  # 并行取最大值，再乘以批次数量
        # phase2&3 local
        comp23 = self.database.get_compsize((s, 1), self.model_type) + self.database.get_compsize((s, 2),
                                                                                                  self.model_type)
        time_phase23 = comp23 / self.devices_speed_matrix[client_id, 0]
        # phase4
        trans4 = self.database.get_transsize((s, 2), self.model_type) + self.database.get_transsize((s, 3),
                                                                                                    self.model_type)
        comp_loads_4 = client_comp4_list[client_id]
        # trans_loads_4 = trans4 * client_dist  # 同理
        trans_mask2 = np.where(client_dist > 0, 1.0, 0.0)
        trans_loads_4 = trans4 * trans_mask2  # 同理
        trans_loads_4[0] = 0.0
        time_phase4 = (comp_loads_4 / self.devices_speed_matrix[client_id]) + (
                trans_loads_4 / self.bandwidth_matrix[client_id])
        time_phase4 = np.max(time_phase4)
        total_time = (time_phase1 + time_phase23 + time_phase4) * b
        client_time_list.append(total_time)
    makespan = max(client_time_list)

    es_total_loads = es_comp1_loads + es_comp4_loads
    es_time_loads = es_total_loads / self.es_flops
    # 计算当前客户端的时间负载，如果是最终，则取最大的客户端
    if self.current_step >= self.total_paths:
        client_total_loads_list = client_comp1_list + client_comp4_list
        # 相加然后只取第一列（客户端）中的最大值
        client_time_loads = client_total_loads_list[:, 0] / self.client_flops
        ctl = np.max(client_time_loads)
        time_load_list = np.concatenate(([ctl], es_time_loads))
    else:
        client_id = self.path_queue[self.current_step]
        client_total_loads = client_comp1_list[client_id][0] + client_comp4_list[client_id][0]
        ctl = client_total_loads / self.client_flops[client_id]
        time_load_list = np.concatenate(([ctl], es_time_loads))

    load_std = np.std(time_load_list)

    return makespan, client_time_list, load_std