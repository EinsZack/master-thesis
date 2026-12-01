import torch


def aggregate_weights_fedavg(global_model, client_updates, data_size_list, device):
    # 检查输入有效性
    if not client_updates:
        raise ValueError("客户端更新列表不能为空")

    # 计算总数据量
    total_data = sum(data_size_list)
    if total_data <= 0:
        raise ValueError("总数据量必须大于零")

    # 初始化全局参数容器
    global_dict = global_model.state_dict()
    # 初始化聚合容器（自动匹配设备）
    aggregated_weights = {
        key: torch.zeros_like(param, device=device)
        for key, param in global_dict.items()
    }

    # 加权聚合
    for client, data_size in zip(client_updates, data_size_list):
        client_dict = client.state_dict()
        # 累加加权参数
        weight = data_size / total_data
        for key in global_dict:
            # 自动处理设备差异（如客户端在GPU，全局在CPU）
            param = client_dict[key].to(device)
            aggregated_weights[key] += param * weight

    # 更新全局模型
    global_model.load_state_dict(aggregated_weights)
    return global_model


def aggregate_weights_fedavg(global_model, client_updates, data_size_list, device):
    # 检查输入有效性
    if not client_updates:
        raise ValueError("客户端更新列表不能为空")
    if any(data_size <= 0 for data_size in data_size_list):
        raise ValueError("data_size 必须为正")

    # 计算总数据量
    total_data = float(sum(data_size_list))
    if total_data <= 0:
        raise ValueError("总数据量必须大于零")

    # 确保全局模型在正确设备上
    global_model = global_model.to(device)
    global_dict = global_model.state_dict()

    # 初始化聚合容器（匹配设备和类型）
    aggregated_weights = {
        key: torch.zeros_like(param, device=device, dtype=torch.float32)
        for key, param in global_dict.items()
    }

    # 加权聚合
    for client, data_size in zip(client_updates, data_size_list):
        client_dict = client.state_dict()
        # 检查模型结构一致性
        if client_dict.keys() != global_dict.keys():
            raise ValueError(
                f"Client model keys do not match global model keys: {client_dict.keys()} vs {global_dict.keys()}")

        weight = float(data_size) / total_data
        for key in global_dict:
            param = client_dict[key].to(device, dtype=torch.float32)
            aggregated_weights[key] += param * weight

    # 更新全局模型
    global_model.load_state_dict(aggregated_weights)
    return global_model

def aggregate_weights_gas(global_model, client_updates, es_model, data_size_list, device):
    # 检查输入有效性
    if not client_updates:
        raise ValueError("客户端更新列表不能为空")
    if any(data_size <= 0 for data_size in data_size_list):
        raise ValueError("data_size 必须为正")

    # 计算总数据量
    total_data = float(sum(data_size_list))
    if total_data <= 0:
        raise ValueError("总数据量必须大于零")

    # 确保全局模型在正确设备上
    global_model = global_model.to(device)
    global_dict = global_model.state_dict()

    # 初始化聚合容器（匹配设备和类型）
    aggregated_weights = {
        key: torch.zeros_like(param, device=device, dtype=torch.float32)
        for key, param in global_dict.items()
    }

    # 加权聚合
    for client, data_size in zip(client_updates, data_size_list):
        client_dict = client.state_dict()
        # 检查模型结构一致性
        if client_dict.keys() != global_dict.keys():
            raise ValueError(
                f"Client model keys do not match global model keys: {client_dict.keys()} vs {global_dict.keys()}")

        weight = float(data_size) / total_data
        for key in global_dict:
            param = client_dict[key].to(device, dtype=torch.float32)
            aggregated_weights[key] += param * weight

    # 更新全局模型
    global_model.load_state_dict(aggregated_weights)
    global_model.combine.load_state_dict(es_model.combine.state_dict())

    # for client in client_updates:
    #     client.split.load_state_dict(global_model.split.state_dict())
    #     client.combine.load_state_dict(global_model.combine.state_dict())
    return global_model

def aggregate_weights_mergesfl(global_model, client_updates, data_size_list, device, es_list, scene):
    # 检查输入有效性
    if not client_updates:
        raise ValueError("客户端更新列表不能为空")

    # 计算总数据量
    total_data = sum(data_size_list)
    if total_data <= 0:
        raise ValueError("总数据量必须大于零")
    weights = [data_size / total_data for data_size in data_size_list]

    if scene == 1:
        # 后半部分combine的参数直接拷贝es的后半
        global_model.combine.load_state_dict(es_list[0].combine.state_dict())
    if scene == 2:
        # 加权平均两个es的参数
        w1 = sum(data_size_list[:2]) / total_data
        w2 = sum(data_size_list[2:]) / total_data
        global_combine_sd = global_model.combine.state_dict()
        es_combine_sd = es_list[0].combine.state_dict()
        es_combine_sd2 = es_list[1].combine.state_dict()
        for key in global_combine_sd.keys():
            global_combine_sd[key] = torch.sum(
                torch.stack([es_combine_sd[key] * w1, es_combine_sd2[key] * w2]),
                dim=0
            )
        global_model.combine.load_state_dict(global_combine_sd)
    if scene == 3:
        # 有5个es，无需加权，直接平均
        es_combine_params = [
            es.combine.state_dict() for es in es_list
        ]
        global_combine_sd = global_model.combine.state_dict()
        for key in global_combine_sd.keys():
            global_combine_sd[key] = torch.mean(
                torch.stack([es_sd[key] for es_sd in es_combine_params]),
                dim=0
            )

        global_model.combine.load_state_dict(global_combine_sd)
    # 前半部分聚合每个client的前半
    client_split_params = [
        client.split.state_dict() for client in client_updates
    ]
    # client_local_params = [
    #     client.local.state_dict() for client in client_updates
    # ]

    global_split_sd = global_model.split.state_dict()
    # global_local_sd = global_model.local.state_dict()
    # 加权平均
    for key in global_split_sd.keys():
        global_split_sd[key] = torch.sum(
            torch.stack([client_sd[key] * w for client_sd, w in zip(client_split_params, weights)]),
            dim=0
        )
    # for key in global_local_sd.keys():
    #     global_local_sd[key] = torch.sum(
    #         torch.stack([client_sd[key] * w for client_sd, w in zip(client_local_params, weights)]),
    #         dim=0
    #     )

    global_model.split.load_state_dict(global_split_sd)
    # global_model.local.load_state_dict(global_local_sd)
    return global_model


def aggregate_weights_fedflas(global_model, client_updates, data_size_list, device, es_list):
    # 和mergesfl不同的地方是，fedflas的es上的模型在训练中就能接收来自全局的梯度并更新，所以聚合时无需更新
    # 只需聚合客户端的参数成为新的全局模型
    # 检查输入有效性
    if not client_updates:
        raise ValueError("客户端更新列表不能为空")

    # 计算总数据量
    total_data = sum(data_size_list)
    if total_data <= 0:
        raise ValueError("总数据量必须大于零")
    weights = [data_size / total_data for data_size in data_size_list]

    # 客户端后半段参数列表
    client_combine_params = [
        client.combine.state_dict() for client in client_updates
    ]
    # 客户端前半段参数列表
    client_split_params = [
        client.split.state_dict() for client in client_updates
    ]

    # 全局后半参数列表，用于装融合后的参数
    global_combine_sd = global_model.combine.state_dict()
    global_split_sd = global_model.split.state_dict()

    # 进行后半的聚合，按照客户端持有的样本量进行加权融合
    for key in global_combine_sd.keys():
        global_combine_sd[key] = torch.sum(
            torch.stack([client_sd[key] * w for client_sd, w in zip(client_combine_params, weights)]),
            dim=0
        )
    global_model.combine.load_state_dict(global_combine_sd)
    # 前半的融合分两步，先将客户端前半加权融合，再和es平均融合
    for key in global_split_sd.keys():
        global_split_sd[key] = torch.sum(
            torch.stack([client_sd[key] * w for client_sd, w in zip(client_split_params, weights)]),
            dim=0
        )
    # for key in global_split_sd.keys():
    #     global_split_sd[key] = torch.mean(
    #         torch.stack([
    #             global_split_sd[key],
    #             es_list[0].split.state_dict()[key],
    #             es_list[1].split.state_dict()[key],
    #             es_list[2].split.state_dict()[key]]),
    #         dim=0
    #     )

    global_model.split.load_state_dict(global_split_sd)

    return global_model

def aggregate_weights_fedflas_mobile(global_model, client_updates, data_size_list, device, es_list):
    # 检查输入有效性
    if not client_updates:
        raise ValueError("客户端更新列表不能为空")

    # 计算总数据量
    total_data = sum(data_size_list)
    if total_data <= 0:
        raise ValueError("总数据量必须大于零")
    weights = [data_size / total_data for data_size in data_size_list]

    client_params = [
        client.state_dict() for client in client_updates
    ]

    global_sd = global_model.state_dict()

    for key in global_sd.keys():
        global_sd[key] = torch.sum(
            torch.stack([client_sd[key] * w for client_sd, w in zip(client_params, weights)]),
            dim=0
        )
    global_model.load_state_dict(global_sd)
    # split部分使用es的参数
    global_model.split.load_state_dict(es_list[0].split.state_dict())

    # return global_model


def aggregate_weights_fedflas_noshare(global_model, client_updates, data_size_list, device):
    # 只需聚合客户端的参数成为新的全局模型
    # 检查输入有效性
    if not client_updates:
        raise ValueError("客户端更新列表不能为空")

    # 计算总数据量
    total_data = sum(data_size_list)
    if total_data <= 0:
        raise ValueError("总数据量必须大于零")
    weights = [data_size / total_data for data_size in data_size_list]

    # 客户端之间参数聚合，按照数据量加权融合
    client_params = [
        client.state_dict() for client in client_updates
    ]
    global_sd = global_model.state_dict()
    for key in global_sd.keys():
        global_sd[key] = torch.sum(
            torch.stack([client_sd[key] * w for client_sd, w in zip(client_params, weights)]),
            dim=0
        )

    global_model.load_state_dict(global_sd)

def aggregate_weights_fedflas_dist(global_model, client_updates, data_size_list, device, es_list):
    # 只需聚合客户端的参数成为新的全局模型
    # 检查输入有效性
    if not client_updates:
        raise ValueError("客户端更新列表不能为空")

    # 计算总数据量
    total_data = sum(data_size_list)
    if total_data <= 0:
        raise ValueError("总数据量必须大于零")
    weights = [data_size / total_data for data_size in data_size_list]

    # 客户端之间参数聚合，按照数据量加权融合
    client_params = [
        client.state_dict() for client in client_updates
    ]
    global_sd = global_model.state_dict()
    for key in global_sd.keys():
        global_sd[key] = torch.sum(
            torch.stack([client_sd[key] * w for client_sd, w in zip(client_params, weights)]),
            dim=0
        )

    global_model.load_state_dict(global_sd)

    return global_model

# 发布或更新模型
def updata_model(global_model, client_list):
    for client in client_list:
        client.load_state_dict(global_model.state_dict())


def updata_model_mergesfl(global_model, client_list, es_list):
    for client in client_list:
        client.load_state_dict(global_model.state_dict())
    for es in es_list:
        es.load_state_dict(global_model.state_dict())


def updata_model_fedflas(global_model, client_list, es_list):
    for client in client_list:
        client.split.load_state_dict(global_model.split.state_dict())
        client.combine.load_state_dict(global_model.combine.state_dict())
    for es in es_list:
        # es.split.load_state_dict(global_model.split.state_dict())
        es.combine.load_state_dict(global_model.combine.state_dict())

def updata_model_fedflas_mobile(global_model, client_list, es_list):
    for client in client_list:
        # client.local.load_state_dict(global_model.local.state_dict())
        client.split.load_state_dict(global_model.split.state_dict())
        client.combine.load_state_dict(global_model.combine.state_dict())
    for es in es_list:
        # es.local.load_state_dict(global_model.local.state_dict())
        # es.split.load_state_dict(global_model.split.state_dict())
        es.combine.load_state_dict(global_model.combine.state_dict())

def updata_model_fedflas_noshare(global_model, client_list, es_list):
    for client in client_list:
        client.load_state_dict(global_model.state_dict())
    for es in es_list:
        es.load_state_dict(global_model.state_dict())
