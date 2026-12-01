# 第三章证据与解释边界

编写日期：2026-10-14（Asia/Shanghai）。
正文临时片段：/root/projects/master-thesis/plan/drafts/20261014/ch03.tex。
本文件及片段仅供主代理合并；未修改主chapters.tex、reference.bib、graduate.tex或实验工程。

## 主材料与版本

- 服务器权威材料快照：/root/projects/master-thesis/materials/research-1/fedflas.pdf。
- 原项目只读副本：/root/projects/mfed/第一个研究点/FedFlas529.pdf。
- Mac只读副本：/Users/eins/研三上/第三个研究点/第一个研究点/FedFlas529.pdf。
- 三份对应源SHA-256已由已有材料索引和本轮服务器哈希核对：117912b96914831f73092ab1dc7ab2cdadc4063923ad1467feb2da18bdf1858c。
- PDF共14页，包括最后两页作者简介。本轮完整阅读论文正文及参考文献；逐页文本索引来自已存在的/root/projects/mfed/tmp/pdfs/FedFlas529.txt，未修改该文件。
- 题名：FedFlas: Accelerating Split Federated Learning via Model Parallelism and Path Offloading。文件名529与文件修改时间不作为发表日期或录用状态证据。
- 主文为作者已有工作扩展，不称本轮重新实测。无新增训练、系统仿真或部署实验。

## 图像原源与裁切

为保持矢量质量，未重画或数字化曲线。服务器内复制一份相同PDF到：
/root/projects/master-thesis/latex/content/figures/draft-ch03/fedflas-source.pdf。
副本SHA-256与源相同。LaTeX使用includegraphics的page、trim、clip裁出图，不含整页正文。
trim单位bp，按left bottom right top顺序；完整页612×792bp。

| 主文标签 | 原图 | PDF页 | trim | 核验 |
|---|---|---:|---|---|
| fig:ch3-path-gradient | Fig.2 | 3 | 45 572 308 50 | 完整保留空间路径/梯度示意，无正文 |
| fig:ch3-epoch | Fig.6 | 9 | 按四子图裁切，详见下文 | 2×2排版，四数据集柱状图、图例和分图标签完整 |
| fig:ch3-convergence | Fig.7 | 10 | 按四子图裁切，详见下文 | 2×2排版，四损失曲线、图例、坐标及分图标签完整；保留190bp底界 |
| fig:ch3-schedule | Fig.8 | 11 | 45 480 305 185 | 两场景曲线和分图标签完整，未纳入旁边Fig.9 |
| fig:ch3-real | Fig.11 | 12 | 45 434 308 235 | 柱图与准确率曲线完整，无原段落 |

Fig.6四个子图trim分别为[45,618,434,50]、[178,618,302,50]、[310,618,170,50]、[442,618,39,50]，每子图宽0.48\\textwidth。
Fig.7四个子图trim分别为[45,602,434,50]、[178,602,306,50]、[306,602,177,50]、[435,602,39,50]，每子图宽0.48\\textwidth。
两图均从原图一排4个改为2×2，仅改变排版，不改变图数据；放大图例、坐标字使学位论文读者更易辨认。

裁图区域已用Mac只读PDFium内存渲染人工核验，未在Mac写论文图像。正文中文caption重新撰写，原图保留原图例。Fig.9没有精确计时表，不用于填写毫秒数。

## 数学表达与原稿定位

| 章节内容/标签 | 原材料 | 处理方式 |
|---|---|---|
| 输出非重叠、完整感受野、参数梯度求和（eq:ch3-output-partition、single-grad、path-grad、grad-equivalence、grad-proof） | 页3—4，Theorem1及原式4—9 | 按分量完整展开，保持原定理假设；补参数版本、共同完整损失梯度条件 |
| 多层感受野递推eq:ch3-receptive-field | 原Fig.2和Fused-Layer机制 | 依据卷积依赖的标准数学推导；不是原文新增实测数据 |
| 输入梯度scatter-add eq:ch3-input-scatter | 原页3式1—2及路径BP描述 | 链式法则明确化，A_p为抽取算子，重叠按转置抽取算子累加；强调不能覆盖/平均 |
| BN/随机操作/池化及优化器一致性条件 | 原定理完整依赖前提的解释 | 数学适用条件扩展；未声称原实验已对这些层逐项验证 |
| 终端重构及共享eq:ch3-client-reconstruction、global-sharing、server-update | 页6 Fig.5，页7原式19—21 | 两聚合层次分离；N_c原符号是批次数，等批量时才与样本量比例一致 |
| 计算/通信/FP-BP时延eq:ch3-pre-time至joint-problem | 页5—6原式10—18 | 基于原模型重写；注明近似、路径共享容量、反向梯度口径与共享代价未全部展开 |
| 组合数binom(s_c+E,E) | 原整数分配约束 | 星与棒计数推导，用于说明规模；未作为NP-hard严格归约 |
| GWO路径数/配置搜索 | 页7 Algorithm1及GWO参考[39] | 原阶段顺序保留；GWO标准更新方程作为背景补充；未声称特定投影细节已获原代码验证 |
| PPO状态动作奖励eq:ch3-mdp、reward及Algorithm2 | 页8原式22、Algorithm2 | 保留原奖励；说明部分配置T的定义影响增量含义，不假定每步必然正收益 |
| PPO剪切目标eq:ch3-ppo | Schulman et al. 2017标准PPO目标 | 方法背景，不是原稿额外实验结果 |
| 搜索成本/动作次数 | 页8末原复杂度说明 | 区分灰狼评价、在线推断、策略训练，避免将O(N)动作次数等同于整体无开销 |

**NP-hard边界**：原稿页6 Lemma1将s_c=1、零通信化约到无关并行机调度。但原式16仅按一个终端分配向量写路径时延，未在简化式中完整证明跨终端共享节点的累计处理时间等于R||Cmax。因此初稿不重述该证明为已严格证明，只做组合结构和搜索规模论述。

**等价边界**：路径求和恢复固定终端、固定批次、固定参数与更新规则下的梯度。跨终端共享改变服务器更新规则，不由路径命题推导所有方法相同收敛轮数。有限精度归约顺序可有舍入差异；最终准确率相近不能代替逐张量误差测试。

## 每项实验数值来源

### 配置表（tab:ch3-settings）

均来自PDF页9，TableII和VI.A：
- 3 ED/5 ES（场景1）、10 ED/5 ES（场景2）。
- ED 31—45 GFLOPS；ES 400—800 GFLOPS。
- ED—ES 10—60 MB/s；Inter-ES 1 Gbps（注意byte/bit单位）。
- Dirichlet α=0.5；输入60×60；GWPPO learning rate 0.001。
- 数据集MNIST、FashionMNIST、CIFAR10、CIFAR100；分别10/10/10/100类，初稿未额外引入样本量。
- 实机设备数量来源页12 VI.D与Fig.10。

### CIFAR100时延（tab:ch3-cifar100-latency及相关分析）

来自PDF页9 VI.B.1明确正文，不读图估点：
- 场景1：FedFlas 161.36s、FedAvg 2592.26s、SFL 1193.61s。
- 场景2：FedFlas 176.87s、FedAvg 799.69s、SFL 354.66s。
- 衍生比值与减少比例按baseline/FedFlas及1−FedFlas/baseline计算，非实测：
  - 场景1相对FedAvg 16.0651→16.07×、减少93.7753→93.78%。
  - 场景1相对SFL 7.3972→7.40×、减少86.4813→86.48%。
  - 场景2相对FedAvg 4.5213→4.52×；相对SFL 2.0052→2.01×。

### 稳定损失终止时间与损失（fig:ch3-convergence分析）

来自PDF页10 VI.B.2正文；按各方法自身loss趋稳，不是统一loss/准确率达标时间：
| 数据集 | FedFlasNS稳定时间/s | FedAvg稳定时间/s | SFL稳定时间/s |
|---|---:|---:|---:|
| MNIST | 231.64 | 691.30 | 710.85 |
| FashionMNIST | 264.69 | 873.63 | 756.72 |
| CIFAR10 | 2310.30 | 11060.65 | 5954.26 |
| CIFAR100 | 7605.51 | 35986.26 | 15959.54 |

稳定loss数值同页：
- FashionMNIST：FedFlas 0.108、MergeSFL 0.1389、GAS 0.1875。
- CIFAR100：FedFlas 0.4523、MergeSFL 1.2528、GAS 1.0896。
- 未从图中填写完整FedFlas稳定时间；未给出缺少的误差区间。

### 完整测试准确率（tab:ch3-accuracy）

原源PDF页11 TableIII，初稿将小数乘100转百分数，保留2位小数。列序MNIST1, MNIST2, FMNIST1, FMNIST2, CIFAR10-1, CIFAR10-2, CIFAR100-1, CIFAR100-2：
- FedAvg：[0.9770,0.9698,0.9133,0.8879,0.7059,0.6799,0.5654,0.4421]
- SFL：[0.9783,0.9723,0.9136,0.8880,0.7110,0.6751,0.5635,0.4419]
- MergeSFL：[0.9727,0.9687,0.9037,0.9031,0.6954,0.7064,0.5553,0.4932]
- GAS：[0.9762,0.9689,0.9079,0.9097,0.7223,0.7203,0.5353,0.4951]
- FedFlasNS：[0.9771,0.9710,0.9043,0.8911,0.7059,0.6918,0.5560,0.4509]
- FedFlas：[0.9821,0.9817,0.9148,0.9099,0.7382,0.7355,0.5841,0.5514]
- 未把百分比相对改进与百分点混用。无标准差或显著性检验数据。

### 调度策略（fig:ch3-schedule分析）

原源PDF页11 VI.C正文：
- 场景1，60MB/s：GWPPO 233.03s、DQN 281.06s、SAC 307.88s。
- 由这些值计算的减少比例：(1−233.03/281.06)*100=17.089→17.09%；(1−233.03/307.88)*100=24.312→24.31%。
- 场景2，60MB/s：GWPPO 162.90s。
- 场景2 SAC带宽20→25MB/s时，时延260.75→271.58s。仅描述观察，不推导普适失败因果。
- 原Fig.9未给可直接核实的分阶段计时值，未新增数字。
- 注意233.03/162.90与Fig.6 CIFAR100的161.36/176.87不是同一个实验图/条件，未混为同配置结果。

### 实机（tab:ch3-real及fig:ch3-real）

原源PDF页12 VI.D正文与Fig.11：
- CIFAR10，3 Raspberry Pi5 ED，2 Jetson Nano+1 PC ES。
- FedFlas 98.77s/epoch、SFL 242.16s/epoch、FedAvg 424.44s/epoch。
- 最终测试准确率：FedFlas 73.69%、SFL 71.12%、FedAvg 71.15%。
- 衍生：SFL/FedFlas 2.4518→2.45×；FedAvg/FedFlas 4.2973→4.30×。
- epoch时延减少：59.2129→59.21%、76.7293→76.73%。
- 最终准确率差：相对SFL 2.57百分点、相对FedAvg 2.54百分点。
- 98.77s并非“训练达到73.69%仅需98.77s”，未这样表述。
- 不将该固定平台推广为真实移动无线实验。

## 引用键

正文仅使用已知外部方法来源：
- mcmahan2017：Communication-Efficient Learning of Deep Networks from Decentralized Data，AISTATS 2017。
- vepakomma2018：Split learning for health: Distributed deep learning without sharing raw patient data，2018，arXiv:1812.00564。
- thapa2022：SplitFed: When Federated Learning Meets Split Learning，AAAI 2022，36(8):8485—8493。
- mirjalili2014：Grey Wolf Optimizer，Advances in Engineering Software 69:46—61，2014。
- schulman2017：Proximal Policy Optimization Algorithms，2017，arXiv:1707.06347。
本人FedFlas原稿是本章工作证据，来源通过本文件记录；主代理可在全论文材料说明中添加fedflas2026条目，但片段没有假定发表状态。

## 需要作者补充但不阻止本轮初稿的材料

1. 本实验实际CNN结构、Cut/Fusion位置、最大路径数、batch size、epoch计数与同步参与规则。
2. FedFlas/FedFlasNS/FedAvg/SFL的学习率、优化器、初始化、数据随机种子、训练终止阈值和重复运行统计。
3. 逐张量前向/参数梯度/切分层输入梯度/更新误差日志，以补充数学命题的实现核验。
4. 同一参数版本下跨终端共享的同步规则；本地保留路径如何进入All-Reduce；实际N_c权重使用样本数还是批次数。
5. 反向到底交换哪些张量，参数梯度与cut梯度的分开通信统计，All-Reduce拓扑与实现。
6. GWO超参数与离散投影规则、PPO状态归一化/网络结构/训练回合/λ/ε，以及未分配路径的T定义。
7. Fig.9原始计时与训练/结构搜索/推断的计时边界；在线环境变化是否重训、训练预算是否公平。
8. 实机设备完整配置、网络链路、测时方法、重复次数和原始日志。
9. 达到共同loss或准确率目标的累计训练时间（如已有日志可整理，无须自动追加实验）。

## 本轮交付统计

初稿中文字符约9786，5幅真实源图、5张表、2个算法、23个公式环境。主代理最终合并、引用库统一与整体编译；本片段无写作提示占位、未生成研究数据或新增性能主张。


## 补充核实的框架与空间推理参考（2026-10-14）

以精确题名查询Crossref；返回记录标题、作者、年份和页码与下述条目匹配。请求入口为https://api.crossref.org/works?rows=2&query.title=（后接URL编码题名）。本轮仅核实书目，不将元数据当作阅读全文后的技术比较证据。

1. MergeSFL: Split Federated Learning with Feature Merging and Batch Size Regulation。
   Yunming Liao, Yang Xu, Hongli Xu, Lun Wang, Zhiwei Yao, Chunming Qiao。
   2024 IEEE 40th International Conference on Data Engineering (ICDE)，2054—2067。
   DOI：10.1109/ICDE60146.2024.00164。
   来源：https://doi.org/10.1109/ICDE60146.2024.00164。
   与FedFlas PDF第13页参考[32]标题作者年份一致，补充核实了页码及DOI。
2. GAS: Generative Activation-Aided Asynchronous Split Federated Learning。
   Jiarong Yang, Yuan Liu。
   Proceedings of the AAAI Conference on Artificial Intelligence，2025，39(20)：21956—21964。
   DOI：10.1609/aaai.v39i20.35503。
   来源：https://doi.org/10.1609/aaai.v39i20.35503。
   与FedFlas PDF第13页参考[35]标题作者年份页码一致，补充核实DOI。
3. DeepThings: Distributed Adaptive Deep Learning Inference on Resource-Constrained IoT Edge Clusters。
   Zhuoran Zhao, Kamyar Mirzazad Barijough, Andreas Gerstlauer。
   IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems，2018，37(11)：2348—2359。
   DOI：10.1109/TCAD.2018.2858384。
   来源：https://doi.org/10.1109/TCAD.2018.2858384。
   **DeepThings未在本FedFlas PDF参考中出现**，其书目信息通过Crossref外部核实；本章暂未添加技术比较或声称FedFlas原稿引用过它。

全稿最终视觉修订：第3章epoch图CIFAR10/CIFAR100子图裁切分别改为307/181与431/39（左右trim，bp），保留完整纵轴且去掉相邻残影；数据点不变。完整活动正文hash以environments/full-draft-verification-20261014.json为准。
