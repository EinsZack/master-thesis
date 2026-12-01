# LeNet / MNIST 单步适配

本阶段范围是标准网络家族的空间切分正确性和模型开销接入，不进行完整收敛训练。仍保留 NumPy 小模型作为回归门槛。

## 网络版本

采用明确固定的 LeNet-5 风格现代变体，共 61,706 个可训练参数：
- 输入为 MNIST 28×28 灰度图，除以 255 后四周补 2 像素，得到 1×32×32。
- Prefix：Conv(1,6,5) → Tanh → AvgPool(2)，输出 6×14×14。
- Middle：Conv(6,16,5) → Tanh → AvgPool(2)，输出 16×5×5。
- Suffix：Flatten → Linear(400,120) → Tanh → Linear(120,84) → Tanh → Linear(84,10)。
- 损失为交叉熵，SGD 学习率 0.01，无动量、Dropout 或 BatchNorm。

架构参考：LeCun 等，Gradient-Based Learning Applied to Document Recognition，1998，DOI 10.1109/5.726791。本实现采用全连接通道的 C3、固定平均池化、线性分类头与交叉熵，区别于原版稀疏 C3、可训练子采样与 RBF 分类器。它也不是尚未取得的第一份工作代码的精确复现。

## 空间切分与同步语义

Prefix/Suffix 保持在客户端，Middle 参数由两个客户端共享。按 Middle 的池化输出行分成 1—5 个非空条带。对于输出行 [a,b)，需要 Cut 输入行 [2a,2b+4)。不同路径在输入侧存在 4 行重叠，输出侧没有重叠。

每条路径使用独立的 Middle 副本和断开计算图的输入消息。输出拼接后计算客户端分类损失，融合梯度按输出行回传。路径参数梯度求和、Cut 梯度按原坐标累加，随后继续 Prefix 反向。两个等 batch 客户端的 Middle 梯度等权平均；Prefix/Suffix 各自更新。全组更新完成才记一个有效 step。

这是单机对分布式计算语义的模拟，不包含真实网络通信。仿真通信仍采用已声明的协调节点归约/广播协议。

## 模型开销和 v2 接口

旧 v1 profile 保留；v2 增加 cut_shape / fusion_shape，分别记录 Cut 与 Fusion 的 NHWC 形状。PyTorch 张量实际采用 NCHW。解码器兼容缺省的 v1 新字段，并继续拒绝未知字段、缺少必填字段和不一致的通信字节数。

profile 按具体路径覆盖计算卷积与全连接 MAC 工作量，MAC=2 FLOP，反向按 dX+dW 估为 2 倍前向。参数、梯度、激活及四类路径消息按实际形状计字节，梯度共享另外计费。池化、Tanh、偏置、损失、梯度重构和内核启动等未计入当前 FLOP 近似；内存是保守预约，不能当作实测峰值。独立保存的 CUDA 分配峰值属于整个本地验证进程。

configs/experiments/lenet_mnist.json 为合成开发环境：两客户端 2.4/3 MFLOP/s、两 ES 60/90 MFLOP/s，无线峰值 10/7 Mbps，骨干 100 Mbps，节点内存 64 MB。选择这些固定参数是为了检查秒级移动流程，不代表 RTX 5090 或真实终端标定；所有策略使用相同参数，不调参数以制造概率策略优势。

## 验收入口

在服务器 code 目录运行：

```bash
CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/reproduce_lenet.py --device cuda:0 --download
```

入口依次运行 CPU float64、指定 GPU float64/float32 的真实 MNIST 验证，再运行原完整验收和 LeNet 移动仿真/窗口扫描。首次使用下载数据，之后可省略 --download。CPU-only 验收使用 --device cpu。显式请求 CUDA 但不可用时会失败，不静默切到 CPU。

数值门槛：
- 两个固定种子、两名客户端、每名客户端四张不重叠的训练图像；
- 1—5 条路径的前向、损失、Fusion/Cut/输入梯度、所有参数梯度和一步更新；
- 两步间使用 (2,3) → (5,1) 条路径，共享更新与独立原生 SGD 路径比较；
- CPU float64 少量有限差分，以及 CPU/GPU 对照；
- float64 rtol=1e-9 / atol=1e-11，float32 rtol=2e-4 / atol=2e-6，TF32 关闭、使用确定性算法。

保存 MNIST 源压缩包的已知 MD5、SHA-256、实际下载 URL、样本下标/标签和预处理，失败运行独立留存。仿真只读取通过验证的不可变 profile 快照。整个新流水线通过后才更新 runs/latest_lenet_verified.json 和当前 LeNet profile。

性能日志是当前共享服务器上的本地软件调用耗时，包含路径复制及 autograd 等成本，不能当作独占 GPU、真实多节点或终端性能结果。不会从有限批次报告分类准确率或收敛结论。
