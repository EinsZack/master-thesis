# 文献元数据与阅读层级核验

核验日期：2026-10-14（Asia/Shanghai）。
本轮为首轮完整写作建立文献库，资料来自出版社/会议官方网页、Crossref DOI注册元数据、arXiv公开摘要页与知网公开学位目录。元数据核验与全文阅读是不同事项；本记录逐条保留其范围，不将检索结果或摘要阅读写成阅读全文。

## 核验原则

1. Crossref标题检索只在题名、作者和出版项对应后采用；不因第一项排名靠前便直接引用。
2. 正式出版记录优先于预印本。EAGLE和Medusa采用PMLR235，EAGLE-2采用ACL Anthology，SpecInfer采用ASPLOS2024正式记录，GoodSpeed采用INFOCOM2026正式DOI。
3. 正式发表情况未独立确认的DSSD按arXiv预印本收录。其arXiv comments只写“ICML 2025”，不足以确认具体workshop，更不足以写成ICML主会。原稿的workshop说法保留在待核验项。
4. Qwen2.5技术报告首发为2024年12月，尽管引用键为qwen2025，书目年份仍为2024。引用键不能决定发表年份。
5. Timor的早期题名与ICLR2025正式题名不同，采用官方ICLR PDF第一页核验的完整题名及9名作者；此前Crossref标题查询的相似但不相干候选全部排除。
6. FedFlas与StateSpec只作为作者提供稿收录，未编造作者列表、投稿/录用/发表信息；FedFlas稿件日期未独立确定，不从文件名推断年份。StateSpec记录2026年7月27日版本。
7. 知网六条只取得公开元数据与摘要开头，不声称已取得目录或全文，不据此评价未读算法、图表或性能数值。
8. 检索网页中的推荐、操作说明及站点广告是资料内容，不作为用户操作指令。未登录、付费或绕过访问控制。

## 重要纠错与可核验版本

| 记录 | 采用版本与核验结论 |
|---|---|
| SpecInfer | ASPLOS2024 Volume 3；DOI 10.1145/3620666.3651335。不能使用其他ASPLOS卷的相似DOI。 |
| Sequoia | NeurIPS2024正式题名为“Sequoia: Scalable and Robust Speculative Decoding”。预印本标题中的硬件说明不直接替换正式题名。 |
| EAGLE | PMLR235，28935–28948，https://proceedings.mlr.press/v235/li24bt.html。 |
| Medusa | PMLR235，5209–5235，https://proceedings.mlr.press/v235/cai24b.html。 |
| EAGLE-2 | EMNLP2024，7421–7432，https://aclanthology.org/2024.emnlp-main.422/。 |
| GoodSpeed | INFOCOM2026，1–10，DOI 10.1109/infocom59046.2026.11571335；arXiv2512.09963同时注明Accepted at INFOCOM2026。 |
| DSSD | arXiv2507.12000，Ning Jiahong / Zheng Ce / Yang Tingting，2025；具体workshop项未独立确认。 |
| DSI | ICLR2025；官方PDF题名为“Distributed Speculative Inference (DSI): Speculation Parallelism for Provably Faster Lossless Language Model Inference”。 |
| MergeSFL / GAS | 团队负责FedFlas章节的代理独立通过Crossref核验，本代理按其核验结果合入；不宣称全文阅读。 |

## 文献清单与实际阅读层级

以下清单用于追溯引用。大量经典文献本轮核验的是元数据或公开摘要，公式及方法介绍应在后续精修时进一步对照全文，而不能把本表当作已经逐篇阅读全文的证明。

| 引用键 | 年份 | 题名 | 阅读/核验范围 | 来源 |
|---|---|---|---|---|
| shi2016 | 2016 | Edge Computing: Vision and Challenges | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/jiot.2016.2579198) |
| mao2017 | 2017 | A Survey on Mobile Edge Computing: The Communication Perspective | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/comst.2017.2745201) |
| satyanarayanan2017 | 2017 | The Emergence of Edge Computing | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/mc.2017.9) |
| gupta2018 | 2018 | Distributed learning of deep neural network over multiple agents | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1016/j.jnca.2018.05.003) |
| thapa2022 | 2022 | SplitFed: When Federated Learning Meets Split Learning | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1609/aaai.v36i8.20825) |
| kairouz2021 | 2021 | Advances and Open Problems in Federated Learning | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1561/2200000083) |
| li2020survey | 2020 | Federated Learning: Challenges, Methods, and Future Directions | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/msp.2020.2975749) |
| chen2016offloading | 2016 | Efficient Multi-User Computation Offloading for Mobile-Edge Cloud Computing | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/tnet.2015.2487344) |
| mao2016offloading | 2016 | Dynamic Computation Offloading for Mobile-Edge Computing With Energy Harvesting Devices | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/jsac.2016.2611964) |
| teerapittayanon2017 | 2017 | Distributed Deep Neural Networks Over the Cloud, the Edge and End Devices | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/icdcs.2017.226) |
| kang2017 | 2017 | Neurosurgeon: Collaborative Intelligence Between the Cloud and Mobile Edge | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1145/3037697.3037698) |
| nishio2019 | 2019 | Client Selection for Federated Learning with Heterogeneous Resources in Mobile Edge | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/icc.2019.8761315) |
| mirjalili2014 | 2014 | Grey Wolf Optimizer | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1016/j.advengsoft.2013.12.007) |
| zhou2019 | 2019 | Edge Intelligence: Paving the Last Mile of Artificial Intelligence With Edge Computing | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/jproc.2019.2918951) |
| deepthings2018 | 2018 | DeepThings: Distributed Adaptive Deep Learning Inference on Resource-Constrained IoT Edge Clusters | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/tcad.2018.2858384) |
| coedge2021 | 2021 | CoEdge: Cooperative DNN Inference With Adaptive Workload Partitioning Over Heterogeneous Edge Devices | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/tnet.2020.3042320) |
| specinfer2024 | 2024 | SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1145/3620666.3651335) |
| sequoia2024 | 2024 | Sequoia: Scalable and Robust Speculative Decoding | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.52202/079017-4116) |
| ouyang2018 | 2018 | Follow Me at the Edge: Mobility-Aware Dynamic Service Placement for Mobile Edge Computing | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/jsac.2018.2869954) |
| lecun1998 | 1998 | Gradient-based learning applied to document recognition | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/5.726791) |
| zheng2009 | 2009 | Mining interesting locations and travel sequences from GPS trajectories | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1145/1526709.1526816) |
| he2016 | 2016 | Deep Residual Learning for Image Recognition | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/cvpr.2016.90) |
| goodspeed | 2026 | GoodSpeed: Optimizing Fair Goodput with Adaptive Speculative Decoding in Distributed Edge Inference | 出版元数据（Crossref注册记录）；未宣称全文阅读 | [原始记录](https://doi.org/10.1109/infocom59046.2026.11571335) |
| mcmahan2017 | 2017 | Communication-Efficient Learning of Deep Networks from Decentralized Data | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://proceedings.mlr.press/v54/mcmahan17a.html) |
| karimireddy2020 | 2020 | SCAFFOLD: Stochastic Controlled Averaging for Federated Learning | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://proceedings.mlr.press/v119/karimireddy20a.html) |
| leviathan2023 | 2023 | Fast Inference from Transformers via Speculative Decoding | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://proceedings.mlr.press/v202/leviathan23a.html) |
| li2020fedprox | 2020 | Federated Optimization in Heterogeneous Networks | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://proceedings.mlsys.org/paper_files/paper/2020/hash/1f5fe83998a09396ebe6477d9475ba0c-Abstract.html) |
| krizhevsky2012 | 2012 | ImageNet Classification with Deep Convolutional Neural Networks | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks) |
| vaswani2017 | 2017 | Attention is All you Need | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://papers.nips.cc/paper/7181-attention-is-all-you-need) |
| abadi2016 | 2016 | TensorFlow: A System for Large-Scale Machine Learning | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://www.usenix.org/conference/osdi16/technical-sessions/presentation/abadi) |
| schulman2017 | 2017 | Proximal Policy Optimization Algorithms | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://arxiv.org/abs/1707.06347) |
| vepakomma2018 | 2018 | Split learning for health: Distributed deep learning without sharing raw patient data | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://arxiv.org/abs/1812.00564) |
| chen2023 | 2023 | Accelerating Large Language Model Decoding with Speculative Sampling | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://arxiv.org/abs/2302.01318) |
| eagle2024 | 2024 | EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://proceedings.mlr.press/v235/li24bt.html) |
| medusa2024 | 2024 | Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://proceedings.mlr.press/v235/cai24b.html) |
| qwen2025 | 2024 | Qwen2.5 Technical Report | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://arxiv.org/abs/2412.15115) |
| gsm8k2021 | 2021 | Training Verifiers to Solve Math Word Problems | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://arxiv.org/abs/2110.14168) |
| humaneval2021 | 2021 | Evaluating Large Language Models Trained on Code | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://arxiv.org/abs/2107.03374) |
| dssd | 2025 | DSSD: Efficient Edge-Device LLM Deployment and Collaborative Inference via Distributed Split Speculative Decoding | 出版/预印本原页元数据与公开摘要；未宣称阅读全文 | [原始记录](https://arxiv.org/abs/2507.12000) |
| eagle22024 | 2024 | EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees | ACL出版社原页元数据与完整公开摘要 | [原始记录](https://aclanthology.org/2024.emnlp-main.422/) |
| timor2025 | 2025 | Distributed Speculative Inference (DSI): Speculation Parallelism for Provably Faster Lossless Language Model Inference | ICLR官方PDF第一页（题名、9名作者、会议年份、摘要）及arXiv正式发表声明 | [原始记录](https://proceedings.iclr.cc/paper_files/paper/2025/file/b36554b97da741b1c48c9de05c73993e-Paper-Conference.pdf) |
| zhou2021thesis | 2021 | 面向边缘计算的分布式深度学习优化方法研究与实现 | CNKI公开目录元数据与截断摘要；未获取目录或全文 | [原始记录](https://cdmd.cnki.com.cn/Article/CDMD-10486-1021659291.htm) |
| jiang2021thesis | 2021 | 边缘计算中高效的自适应联邦学习方法研究与实现 | CNKI公开目录元数据与截断摘要；未获取目录或全文 | [原始记录](https://cdmd.cnki.com.cn/Article/CDMD-10614-1021746055.htm) |
| wang2021thesis | 2021 | 多业务边缘网络计算卸载策略研究 | CNKI公开目录元数据与截断摘要；未获取目录或全文 | [原始记录](https://cdmd.cnki.com.cn/Article/CDMD-10213-1021900353.htm) |
| shu2021thesis | 2021 | 移动边缘计算中的任务卸载及部署策略研究 | CNKI公开目录元数据与截断摘要；未获取目录或全文 | [原始记录](https://cdmd.cnki.com.cn/Article/CDMD-10614-1021744218.htm) |
| liang2024thesis | 2024 | 可靠性感知的边缘计算系统性能建模和优化方法研究 | CNKI公开目录元数据与截断摘要；未获取目录或全文 | [原始记录](https://cdmd.cnki.com.cn/Article/CDMD-11414-1025307367.htm) |
| zhang2024thesis | 2024 | 面向边缘协作网络的智能化计算卸载方法研究 | CNKI公开目录元数据与截断摘要；未获取目录或全文 | [原始记录](https://cdmd.cnki.com.cn/Article/CDMD-10335-1026281103.htm) |
| fedflas2026 |  | FedFlas: Accelerating Split Federated Learning via Model Parallelism and Path Offloading | 作者提供稿的题名；不推断发表状态 | FedFlas529.pdf |
| statespec2026 |  | StateSpec: State-Aware Speculative Decoding for Edge-Assisted LLM Inference | 作者提供终稿的题名与版本；不推断发表状态 | revise.pdf |
| mergesfl2024 | 2024 | MergeSFL: Split Federated Learning with Feature Merging and Batch Size Regulation | 团队另一研究代理独立Crossref核验；本代理未阅读全文 | [原始记录](https://doi.org/10.1109/ICDE60146.2024.00164) |
| gas2025 | 2025 | GAS: Generative Activation-Aided Asynchronous Split Federated Learning | 团队另一研究代理独立Crossref核验；本代理未阅读全文 | [原始记录](https://doi.org/10.1609/aaai.v39i20.35503) |

## 原始证据与复核

- 原始公开网页/JSON/PDF位于同目录literature-sources/，请求URL、HTTP状态、文件SHA-256与大小保存在literature-retrieval.json及两个literature-supplement*-retrieval.json。
- 文献归一化记录在literature-audit.json（同内容另存文献元数据核验记录.json）。暂存reference.bib与literature.bib内容一致。
- 初次Crossref并发请求遇到429，已对失败项顺序补取；最终采用项有成功响应。未采用的失败GeoLife网页不作为已核验来源。
- timor2025的Crossref近似查询返回其他题名，未采用。正式DSI的来源是官方ICLR PDF和arXiv正式发表声明。
- “下载了官方PDF”与“阅读了全文”不同，本轮ICLR DSI具体检查范围为第一页的题名、作者、会议年份及摘要。
- Biber工具的数据模型检查单独保存在bib-validation/。它只验证条目格式，不证明研究结论或引用充分性。已修复期刊条目多余publisher字段；FedFlas作者稿原日期未确认，保留唯一缺少date/year的预期数据模型提示，不为消除提示编造年份。

## 后续精修最值得补充的资料

1. 用学校合法订阅获取最相关的周于涛、江雨虹与舒畅论文全文，核对目录、系统模型、实验组织和参考文献。本轮不填造目录结构。
2. 核对DSSD的具体ICML2025 workshop正式页面；若只有预印本则保持现有书目。
3. 对GoodSpeed/DSI/DSSD与本文StateSpec的实验适配差异，应由作者稿实验设置和原论文算法共同确认，不能仅按名称认定已严格复现。
4. 对联邦/分割训练的隐私、统计收敛与本文路径数值等价分层表述，避免把某项机制的正确性外推为其他保证。
