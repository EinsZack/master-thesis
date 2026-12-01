import torch
from fvcore.nn import FlopCountAnalysis, flop_count_table

from models.SplitLeNet_12 import SplitLeNet12, SplitLeNet_split, SplitLeNet_combine
# from models.SplitLeNet import SplitLeNet, SplitLeNet_split, SplitLeNet_combine
# from models.MobileNet124 import MobileNet, MobileNet_split, MobileNet_combine, MobileNet_local
# from models.SplitLeNet_12_100 import *

# ==========================LeNet12=========================
# model_split = SplitLeNet_split().eval()
# model_combine = SplitLeNet_combine().eval()
# split_inputsize = (64, 3, 76, 76)
# combine_inputsize = (196, 12*12*128)
# split_tensor = torch.randn(split_inputsize)
# combine_tensor = torch.randn(combine_inputsize)

# ==========================LeNet5=========================
# model_split = SplitLeNet_split().eval()
# model_combine = SplitLeNet_combine().eval()
# split_inputsize = (64, 1, 60, 60)
# combine_inputsize = (64, 12*12*64)
# split_tensor = torch.randn(split_inputsize)
# combine_tensor = torch.randn(combine_inputsize)

# ==========================MobileNet=========================
# model_local = MobileNet_local().eval()
# model_split = MobileNet_split().eval()
# model_combine = MobileNet_combine().eval()
# split_inputsize = (64, 3, 226, 226)
# combine_inputsize = (64, 1024, 12, 12)
# split_tensor = torch.randn(split_inputsize)
# combine_tensor = torch.randn(combine_inputsize)

# ==========================LeNet12_100=========================
model_split = SplitLeNet_split().eval()
model_combine = SplitLeNet_combine().eval()
split_inputsize = (64, 3, 60, 60)
combine_inputsize = (64, 4*4*128)
split_tensor = torch.randn(split_inputsize)
combine_tensor = torch.randn(combine_inputsize)


flops_split = FlopCountAnalysis(model_split, split_tensor)
flops_combine = FlopCountAnalysis(model_combine, combine_tensor)
# 输出各层计算量表格
print("split阶段FLOPs统计：")
print(flop_count_table(flops_split))
print("combine阶段FLOPs统计：")
print(flop_count_table(flops_combine))

# 输出总FLOPs
# print(f"总FLOPs: {flops.total()}")

# time1 = (0.823+8.493+3.968+7.339)*3*1024/35813 + (29.764-0.823-8.493-3.968-7.339)*3*1024/735531 + 64*32*60*60*4/1024/1024/50
# time1 = (0.823+8.493)*3*1024/35813 + (29.764-0.823-8.493)*3*1024/735531 + 64*64*28*28*4/1024/1024/50
# time1 = (0.823+8.493)*3*1024/33303 + (29.764-0.823-8.493)*3*3*1024/735531 + 64*64*28*28*4/1024/1024/50
# print(time1*282)
# print(time1*187)
# print(time1*93)

# # 这里是FMNIST的时间计算
# # fedavg
# # time1 = (2.048*1024 + 71.478)*3/35813
# time1 = (2.048*1024 + 71.478)*3/33303
# # print(time1 * 288)  # scene1
# # print(time1 * 177)  # scene2
# print(time1 * 104)  # scene3
#
# # sfl
# # time2 = (0.161*1024)*3/35813 + (1.887*1024 + 71.478)*3/735531 + 64*32*28*28*4/1024/1024/50
# time2 = (0.161*1024)*3/33303 + (1.887*1024 + 71.478)*3/735531 + 64*32*28*28*4/1024/1024/50
# # print(time2 * 288)
# # print(time2 * 177)
# print(time2 * 104)
# # mergesfl
# # time3 = (0.161*1024)*3/35813 + (1.887*1024 + 71.478)*3*3/735531 + 64*32*28*28*4/1024/1024/50
# time3 = (0.161*1024)*3/33303 + (1.887*1024 + 71.478)*3*3/735531 + 64*32*28*28*4/1024/1024/50
# # print(time3 * 288)
# # print(time3 * 177)
# print(time3 * 104)

# # 这里是CIFAR100的时间计算
# # fedavg
# time1 = (2.048*1000 + 71.478)*3/35813
# time1 = (2.048*1000 + 71.478)*3/33303
# # print(time1 * 288)  # scene1
# print(time1 * 264)  # scene1
# # print(time1 * 177)  # scene2
# print(time1 * 104)  # scene3
#
# # sfl
# time2 = (35.62*1024)*3/35813 + (81.598*1024)*3/735531 + 64*64*60*60*4/1024/1024/50
# time2 = (35.62*1024)*3/35813 + (81.598*1024)*3/735531 + 64*64*60*60*4/1024/1024/50
# time2 = (35.62*1024)*3/33303 + (81.598*1024)*3/735531 + 64*64*60*60*4/1024/1024/50
# print(time2 * 264)
# print(time2 * 161)
# print(time2 * 76)

# # mergesfl
# time3 = (35.62*1024)*3/35813 + (81.598*1024)*3*3/735531 + 64*64*60*60*4/1024/1024/50
# time3 = (35.62*1024)*3/35813 + (81.598*1024)*3*3/735531 + 64*64*60*60*4/1024/1024/50
# time3 = (35.62*1024)*3/33303 + (81.598*1024)*3*3/735531 + 64*64*60*60*4/1024/1024/50
# print(time3 * 264)
# print(time3 * 161)
# print(time3 * 76)

# GAS
