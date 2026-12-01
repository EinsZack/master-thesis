# AlexNet模型、数据与工作量边界

本扩展使用 torchvision 的 AlexNet 实现：输入为224×224 RGB、分类头10类，Dropout设为0以检查确定性梯度；卷积不分组。这是公开标准网络的明确变体，不是2012年原版分组结构或已训练精度的复现。参考 Krizhevsky, Sutskever, Hinton, *ImageNet Classification with Deep Convolutional Neural Networks*, NeurIPS 2012，以及 torchvision AlexNet 文档。

CIFAR-10来自多伦多大学官方文件，分段下载拼接后核对torchvision记录的出版方MD5，再由数据类核对解压后各批次。source.json保存官方URL、MD5、SHA256。数据参考 Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009。固定取训练数据前两个图像，RGB/255、双线性32→224、(x−0.5)/0.5，用于梯度与更新正确性，不估计精度或泛化能力。

- 前段：conv1/relu/pool/conv2/relu/pool。
- Cut张量：N×192×13×13。
- 中段：conv3/relu/conv4/relu/conv5/relu。
- Fusion张量：N×256×13×13。
- 后段：最后maxpool、自适应6×6池化、原分类头的10类变体。
- 空间路径：按13行输出划为1、2、3、4、5份。每条路径保留3行感受野halo，独立执行全部三层卷积，然后裁出对应输出。不能把整体计算量简单除以路径数。
- 消息：输入、输出、输出梯度、输入梯度显式断开计算图；路径参数梯度相加，Cut重叠部分按原坐标相加。两个等batch终端中段梯度求平均，本地前后段分别更新。
- profile：卷积/全连接MAC=2 FLOP，BP=2×FP，SGD每参数2 FLOP；全部halo冗余计算计费，融合输出总字节守恒。池化、ReLU、偏置、损失、框架和内核调用未直接计入；不能据此称为设备精确计时。

验收入口为 scripts/validate_alexnet.py。CPU float64与GPU2 float32，种子7/19，单客户端1/2/3/5路径；两客户端先2/3再5/1路径执行两次共享更新。独立未切分模型与切分消息实现比较logits、loss、Cut/输入梯度、所有参数梯度与更新。固定容差float64 atol=2e-9/rtol=2e-7，float32 atol=3e-5/rtol=3e-4，不根据结果调宽。只有全部通过才更新 runs/latest_alexnet_verified.json。

LeNet仍为主模型。AlexNet用于考察标准深层卷积结构、较大消息和halo开销的可用性，不作为完整训练收敛研究。CPU/GPU校准来自另一个独立运行，包含随机形状输入和15次样本，属于服务器硬件代理；不能将CPU乘以1/20的弱终端敏感性称为实测手机。
