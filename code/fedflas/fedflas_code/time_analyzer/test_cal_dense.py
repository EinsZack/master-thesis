import torch
from fvcore.nn import FlopCountAnalysis, flop_count_table

# from models.SplitLeNet_32 import *
# from models.SplitLeNet_12 import*
# from models.SplitLeNet import *
# from models.SplitLeNet_12_100 import *

# ==========================LeNetLite=========================
# from models.SplitLeNet_32 import *

# model_split = SplitLeNet_split().eval()
# model_combine = SplitLeNet_combine().eval()
# split_inputsize = (64, 1, 60, 60)
# combine_inputsize = (64, 12*12*64)
# split_tensor = torch.randn(split_inputsize)
# combine_tensor = torch.randn(combine_inputsize)

# ==========================LeNet=========================
# from models.SplitLeNet import *
#
# model_split = SplitLeNet_split().eval()
# model_combine = SplitLeNet_combine().eval()
# split_inputsize = (64, 1, 60, 60)
# combine_inputsize = (64, 12*12*64)
# split_tensor = torch.randn(split_inputsize)
# combine_tensor = torch.randn(combine_inputsize)

# ==========================LeNet12=========================
# from models.SplitLeNet_12 import*
#
# model_split = SplitLeNet_split().eval()
# model_combine = SplitLeNet_combine().eval()
# split_inputsize = (64, 3, 124, 124)
# combine_inputsize = (196, 12*12*128)
# split_tensor = torch.randn(split_inputsize)
# combine_tensor = torch.randn(combine_inputsize)

# ==========================LeNet12_100=========================
# from models.SplitLeNet_12_100 import *
#
# model_split = SplitLeNet_split().eval()
# model_combine = SplitLeNet_combine().eval()
# split_inputsize = (64, 3, 124, 124)
# combine_inputsize = (64, 12*12*256)
# split_tensor = torch.randn(split_inputsize)
# combine_tensor = torch.randn(combine_inputsize)
#
#
# flops_split = FlopCountAnalysis(model_split, split_tensor)
# flops_combine = FlopCountAnalysis(model_combine, combine_tensor)
# # 输出各层计算量表格
# print("卷积层FLOPs统计：")
# print(flop_count_table(flops_split))
# print("全连接FLOPs统计：")
# print(flop_count_table(flops_combine))
#
# # 输出总FLOPs
# print(f"卷积层总FLOPs: {flops_split.total()/1000000.0} MFLOPs")
# print(f"全连接总FLOPs: {flops_combine.total()/1000000.0} MFLOPs")

# time1 = (0.823+8.493+3.968+7.339)*3*1024/35813 + (29.764-0.823-8.493-3.968-7.339)*3*1024/735531 + 64*32*60*60*4/1024/1024/50
# time1 = (0.823+8.493)*3*1024/35813 + (29.764-0.823-8.493)*3*1024/735531 + 64*64*28*28*4/1024/1024/50
# time1 = (0.823+8.493)*3*1024/33303 + (29.764-0.823-8.493)*3*3*1024/735531 + 64*64*28*28*4/1024/1024/50
# print(time1*282)
# print(time1*187)
# print(time1*93)

# ==============================================================================
# # 这里是MNIST的时间计算
# # fedavg
# time1 = (2053.898)*3/35813
# time1 = (2053.898)*3/33303
# print(time1 * 328)  # scene1
# # print(time1 * 177)  # scene2
# print(time1 * 98)  # scene3

# # sfl
# time2 = (0.161*1000)*3/35813 + (1892.898)*3/735531 + 64*32*28*28*4/1024/1024/50
# time2 = (0.161*1024)*3/33303 + (1892.898)*3/735531 + 64*32*28*28*4/1024/1024/50
# print(time2 * 328)
# # print(time2 * 177)
# print(time2 * 98)
# # mergesfl
# time3 = (0.161*1024)*3/35813 + (1892.898)*3*3/735531 + 64*32*28*28*4/1024/1024/50
# time3 = (0.161*1024)*3/33303 + (1892.898)*3*2/735531 + 64*32*28*28*4/1024/1024/50
# print(time3 * 328)
# print(time3 * 177)
# print(time3 * 98)

# # GAS
# time3 = (0.161*1024)*3/35813 + ((1892.898)*3*3+93.33)/735531 + 64*32*28*28*4/1024/1024/50
# time3 = (0.161*1024)*3/33303 + ((1892.898)*3*2+93.33)/735531 + 64*32*28*28*4/1024/1024/50
# print(time3 * 328)
# print(time3 * 177)
# print(time3 * 98)


# ===============================================================================
# # 这里是FMNIST的时间计算
# # fedavg
# time1 = (2.048*1024 + 71.478)*3/35813
# time1 = (2.048*1024 + 71.478)*3/33303
# print(time1 * 288)  # scene1
# # print(time1 * 177)  # scene2
# print(time1 * 104)  # scene3
#
# # sfl
# time2 = (0.161*1000)*3/35813 + (1.887*1000 + 71.478)*3/735531 + 64*32*28*28*4/1024/1024/50
# time2 = (0.161*1000+1.887*1000 + 71.478)*3/35813
# time2 = (0.161*1024)*3/33303 + (1.887*1024 + 71.478)*3/735531 + 64*32*28*28*4/1024/1024/50
# print(time2 * 288)
# # print(time2 * 177)
# print(time2 * 104)
# # mergesfl
# time3 = (0.161*1000)*3/35813 + (1.887*1000 + 71.478)*3*3/735531 + 64*32*28*28*4/1024/1024/50
# time3 = (0.161*1000)*3/33303 + (1.887*1000 + 71.478)*3*2/735531 + 64*32*28*28*4/1024/1024/50
# # print(time3 * 288)
# # print(time3 * 177)
# print(time3 * 104)
# # GAS
# time3 = (0.161*1000)*3/35813 + (((1.887*1000 + 71.478)*3*3)+93.33)/735531 + 64*32*28*28*4/1024/1024/50
# time3 = (0.161*1000)*3/33303 + (((1.887*1000 + 71.478)*3*2)+93.33)/735531 + 64*32*28*28*4/1024/1024/50
# print(time3 * 288)
# print(time3 * 104)

# ==============================================================================
# # 这里是CIFAR10的时间计算
# # fedavg
# time1 = (30703.751)*3/35813
# time1 = (30703.751)*3/33303
# print(time1 * 282)  # scene1
# # print(time1 * 177)  # scene2
# print(time1 * 93)  # scene3

# # sfl
# time2 = (9316)*3/35813 + (21387.751)*3/735531 + 64*32*60*60*4/1024/1024/50
# time2 = (9316)*3/35813 + (21387.751)*3/735531 + 64*32*60*60*4/1024/1024/50
# time2 = (9316)*3/33303 + (21387.751)*3/735531 + 64*32*60*60*4/1024/1024/50
# print(time2 * 282)
# print(time2 * 161)
# print(time2 * 93)

# # mergesfl
# time3 = (9316)*3/35813 + (21387.751)*3*3/735531 + 64*32*60*60*4/1024/1024/50
# time3 = (9316)*3/35813 + (21387.751)*3*3/735531 + 64*32*60*60*4/1024/1024/50
# time3 = (9316)*3/33303 + ((21387.751)*3*2+)/735531 + 64*32*60*60*4/1024/1024/50
# print(time3 * 282)
# print(time3 * 161)
# print(time3 * 93)

# # GAS
# time3 = (9316)*3/35813 + ((21387.751)*3*3+490.752)/735531 + 64*32*60*60*4/1024/1024/50
# time3 = (9316)*3/33303 + ((21387.751)*3*2+490.752)/735531 + 64*32*60*60*4/1024/1024/50
# print(time3 * 282)
# print(time3 * 161)
# print(time3 * 93)

# ===============================================================================
# # 这里是CIFAR100的时间计算
# # fedavg
# time1 = (116808.027)*3/35813
# time1 = (116808.027)*3/33303
# print(time1 * 264)  # scene1
# # print(time1 * 177)  # scene2
# print(time1 * 76)  # scene3
#
# # sfl
# time2 = (35.62*1000)*3/35813 + (81.598*1000)*3/735531 + 64*64*60*60*4/1024/1024/50
# time2 = (35.62*1000)*3/35813 + (81.598*1000)*3/735531 + 64*64*60*60*4/1024/1024/50
# time2 = (35.62*1000)*3/33303 + (81.598*1000)*3/735531 + 64*64*60*60*4/1024/1024/50
# print(time2 * 264)
# print(time2 * 161)
# print(time2 * 76)

# # mergesfl
# time3 = (35.62*1000)*3/35813 + (81.598*1024)*3*3/735531 + 64*64*60*60*4/1024/1024/50
# time3 = (35.62*1000)*3/35813 + (81.598*1024)*3*3/735531 + 64*64*60*60*4/1024/1024/50
# time3 = (35.62*1000)*3/33303 + (81.598*1024)*3*2/735531 + 64*64*60*60*4/1024/1024/50
# print(time3 * 264)
# print(time3 * 161)
# print(time3 * 76)

# GAS
# time3 = (35.62*1000)*3/35813 + ((81.598*1024)*3*3+8570)/735531 + 64*64*60*60*4/1024/1024/50
# time3 = (35.62*1000)*3/33303 + ((81.598*1024)*3*2+8570)/735531 + 64*64*60*60*4/1024/1024/50
# print(time3 * 264)
# print(time3 * 76)
