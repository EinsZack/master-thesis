# 第4章初稿证据清单（2026-10-14）

## 交付与写作定位

- 初稿：`/root/projects/master-thesis/plan/drafts/20261014/ch04.tex`。临时独立章节片段，供主代理合并进唯一 `latex/content/thesis/graduate/chapters.tex`，不作为长期拆章结构。
- 8节、5张既有图、6张正文表、1个截止风险算法；约9350中文字符。
- 标签保持 `chap:04-mobile-training`，继承第3章 `chap:03-fedflas`。
- 问题定位是完整训练步建模、历史情景配置选择和净收益边界，未宣称概率策略稳定提升完成率、收敛加速或真实移动部署。

## 权威状态与遵守范围

已经通过SSH读取论文项目AGENTS、README、写作计划和整体构思，以及实验项目AGENTS、开发计划、README、latest_verified，另逐项读取最新研究指针。当前仍为：

| 指针 | 权威目录 |
|---|---|
| `latest_thesis_report.json` | `/root/projects/mfed/code/runs/analysis/20261013T085427-c248215d` |
| `latest_thesis_verified.json` | `/root/projects/mfed/code/runs/analysis/20261013T084437-7bc38a8a` |
| `latest_thesis_native.json` | `/root/projects/mfed/code/runs/analysis/20261013T083449-938035b7` |

未从Mac迁移前副本推断状态，没有修改实验源代码、配置、开发计划和运行证据，也没有重跑训练或仿真。只有33份现有报告、指标、模型核验、协议及5张图单份导入论文项目（约1.83MB），后补入一份预测选参记录。没有整树复制、导入轨迹窗口/原始数据/权重/虚拟环境/33MB原结果JSONL。每个目标存在时先比较SHA，全部相同后才复用。

主要数学依据：`/root/projects/mfed/docs/方法与数学建模.md` 的2026-10-13修订；不使用早期“终点概率+两同步点期望代价”替代最新方法。针对DAG，另直接核对 `code/src/mfedflas/simulation/tasks.py`：准备屏障、逐路径输入/前向/输出、后段前反向、逐路径反向/Cut梯度、节点内参数贡献、协调归约、广播、更新及最终屏障；本地更新依赖前段反向与归约，不能强行串在所有中段更新之后。

## 快照来源和哈希

统一快照目录：`/root/projects/master-thesis/materials/research-3/current-20261014/`。

逐文件完整SHA-256、字节数、原始绝对路径和目标路径见：

- `source-manifest.json`：33项报告/指标/协议/模型与图的单份来源。
- `native-provenance-sources.json`：5份native证据/协议/完成/manifest/编译记录。原C++源哈希、二进制哈希、g++13.3版本、禁fast-math与ffp-contract=off标志完整保留，没有复制源代码或动态库。
- `predictor-selection-source.json`：后加入 `predictor-selection.json`，源为 `/root/projects/mfed/code/runs/analysis/20261013T073803-1923929e/selection.json`。

方法/边界辅助快照包括：数学方案、补充协议、复现说明、基线对应、LeNet/AlexNet验收文档、确认集数据协议/摘要/质量审计、冻结矩阵、正式验收和积分细化。

## 图表对应与核对

全部图来自权威报告同一目录，未重绘或改变数值，目标为 `latex/content/figures/draft-ch04/`。5张PNG已逐张视觉检查中文与显示量：

| 正文图标签 | 源文件 | 口径 |
|---|---|---|
| `fig:ch04-timeline` | `11_trajectory_timeline.png` | 按AP变化最多选的局部样例，仅说明机制；示例1次切换，不代表总体或策略优势 |
| `fig:ch04-core` | `01_core_completion.png` | 198/9全新用户主LeNet矩阵；仅此新用户集，没有把它错误标成CV图 |
| `fig:ch04-paired` | `03_paired_effects.png` | 风险相对静态/恒速的配对**完成率差**，不是截尾耗时图；区间未多重比较校正 |
| `fig:ch04-native` | `13_native_acceleration.png` | 原Python与native中位搜索及统一/真实计费完成率；18204选择一致 |
| `fig:ch04-failure` | `12_failure_cost.png` | 4样本/2秒失败及拒绝样本的**累计**GFLOP/MB，不是平均成本；正文单列16样本8秒平均成本并标清 |

正文表来源如下：

| 表标签 | 来源 |
|---|---|
| `tab:ch04-dag` | 数学方案、最新接口扩展与直接核对的tasks.py依赖 |
| `tab:ch04-data` | `dataset-summary.json`、数据协议、补充协议、验收113用户记录 |
| `tab:ch04-numerics` | LeNet核验文档、lenet CPU equivalence、AlexNet equivalence与正式验收 |
| `tab:ch04-core` | metrics.json 中 charged=false；正文列best_static/persistence/constant_velocity/risk/future_reference，由主报告再次核对 |
| `tab:ch04-native` | 主metrics.json和native_metrics.json相同条件risk的中位耗时，native charged=true的完成数 |
| `tab:ch04-sensitivity` | metrics.json sensitivity，64窗，charged=false的best_static/risk |

## 关键数值的确切来源

1. 24区域、训练960/79、验证576/25、测试198/9：数据summary/protocol；1734窗及162069点：最新开发计划第12节与报告的逐行核验。新确认集排除此前8位已见测试用户，不能写成全部独立新数据。
2. 590窗口/113用户：cv两条件与正式验收；每折重新拟合/选参，但地区固定。6068是窗口-条件记录，48条件=8core+10proxy+19sensitivity+2cv+9scale；不能当6068独立移动样本。
3. 55候选来自1至5路径对本地/两个ES的整数分配；多终端128有限共同池；候选15/30嵌套子集已采用修正后的共同池敏感性运行。
4. 预测确认参数k=9、lambda=1，验证Brier0.146816：predictor-selection.json；固定历史10/30秒、相对位移0/1/2/4/8/12/20/30/45/60秒、尺度下限0.5来自数学方案。
5. 主成功数：LeNet4/2强静态188、risk188、持留186；16/8强静态193、risk193、恒速192（均n198）；同池future_reference分别188/193。16样本2/4秒均0；4样本4/8/16秒均198。
6. CV16/8静态565、risk566、恒速566（n590），risk-static配对差1/590；簇区间[0,0.005329550040194837]包含零。CV4/2静态550、risk550、持留541、恒速547。
7. 配对时间：4/2为-0.006337771964115057s；16/8为-0.023727032247413713s。决策改变比例分别0.8535353535353535与0.8131313131313131，来源paired_effects.json。均为共同10ms配置质量，不直接当实时净改善。
8. 主搜索：risk4/2 Python中位1.091814890736714s，16/8为1.5114619832020253s；原Python charged=true两条件皆0/198。native分别0.012797275558114052s和0.016139516606926918s；charged=true完成186/198和193/198。CV4/2为542/590；AlexNet proxy b1为80/198，统一10ms为85/198。
9. native计费截尾：4/2 risk1.9475224478786546s，静态1.9511766026327129s；16/8 risk7.617069467133804s，静态7.634800034271966s。正文并列计费后的成功数与均值，没有用平均收益减中位搜索伪造净值。
10. 预测Brier：8s持留0.3030303/恒速0.0808081/learned0.06853945，20s持留0.7272727/恒速0.2727273/learned0.25278472；8s/20s真实outside_count为7/26，来自prediction_metrics.json。
11. 86回归和积分细化最大差9.460502499858414e-05s：verified-acceptance.json及verified-tick_refinement.json；18204选择一致：最新native结论与native_acceptance。
12. AlexNetCPU max_abs5.204170427930421e-18、max_update_abs6.938893903907228e-18；GPU max_abs5.564652383327484e-07、max_update_abs5.587935447692871e-09：alexnet-equivalence.json。比较项含梯度等数值，不是训练精度。
13. 8终端8秒：native median0.800659108441323s，统一截尾2.0202285109375304s、计费2.8184749978692913s，均12/12，仅构造组描述。
14. 16/8失败5窗：static平均FLOP23017172.087093785、bytes350361.6；risk FLOP22993168.032280885、bytes384768。来自metrics.json，不与4/2累计失败图混淆。
15. 基本资源直接核对thesis_setup.py：默认client2.4e6、ES60e6/90e6FLOP/s；无线10e6/7e6 bit/s；骨干100e6bit/s；AP250m/切换0.3s。仅声明参数，非真实手机；代理CPU/GPU与1/20弱终端仍保留边界。

## 引用键与最低元数据

正文只用已核实的4个键：

- `zheng2009`：Zheng et al., Mining Interesting Locations and Travel Sequences from GPS Trajectories, WWW 2009。GeoLife公开数据来源，主代理统一准确作者/页码等字段。
- `ouyang2018`：Tao Ouyang, Zhi Zhou, Xu Chen, Follow Me at the Edge: Mobility-Aware Dynamic Service Placement for Mobile Edge Computing, IEEE JSAC, 2018, DOI10.1109/JSAC.2018.2869954。只声称单步思想适配，没有严格复现长期CA/DA。
- `lecun1998`：LeCun et al., Gradient-Based Learning Applied to Document Recognition, 1998, DOI10.1109/5.726791。指定LeNet变体，不复现原精度。
- `krizhevsky2012`：Alex Krizhevsky, Ilya Sutskever, Geoffrey E. Hinton, ImageNet Classification with Deep Convolutional Neural Networks, NeurIPS 2012。指定torchvision无分组10类dropout0变体。

未在主张中把额外学术文献视为本文实测资源的来源。无新增不确定引用条目。

## 编译与视觉检查

- 用工作nwputhesis模板建立临时单章check，含同一字体/页边距/数学、算法环境；只有交叉章label及文献库尚未接入。
- 初次前导因主入口新加入legacy algorithmic与模板algpseudocode冲突而失败，失败日志保留：`logs/build/draft-ch04-20261014.log`。已通知主代理修正入口，未修改模板类/infra。
- 修正为algpseudocode后，独立单章构建成功，16页；`build/runs/draft-ch04-20261014-r2/check-ch04.pdf`和同名日志。无Overfull、Missing character或Undefined control；仅2处表格Underfull，以及单章预期的外部第3章/4个文献key未解析提示。
- 后续图caption逐张核对并修正累计/平均和完成率差含义。主代理合并全稿后需进行最终全文编译和引用收敛验收。

## 完成本轮后可向用户提出的补充需求

1. 如要求第三研究点成为“稳定超越强基线”的独立性能创新，需先确定具有可验证净收益的新科学假设；当前资料不支持该措辞，不能用增加类似图表或事后筛样弥补。
2. 目标移动终端与无线/AP配置标定；服务器代理、GPS轨迹不提供同期真实通信/硬件证据。
3. 第二独立移动数据集、更多新用户/地区及相关移动场景；需明确新协议，不能将现有跨条件重复视为新增样本。
4. 若学校或导师要求特定长期服务迁移算法原样比较，需要统一长期状态/迁移预算/目标后再复现；当前只有明确文献思想适配。
5. 原FedFlas代码和真实通信共享协议若可获得，可进一步核对原梯度共享账目；当前协调归约/广播是本章声明实现，并非原All-Reduce实测。

以上需求不阻塞本轮基于真实已有证据的完整初稿。

最终单章复核：`build/runs/draft-ch04-20261014-r3/check-ch04.pdf`，16页；日志`logs/build/draft-ch04-20261014-r3.log`，数值表格使用左对齐修正后无Underfull/Overfull、缺字或未定义命令。跨章引用和文献由主代理合并后验收。

视觉验收：16页全页概览和第8/11/13页重点表格/统计页面检查通过，16页中15页为章节内容，末页是模板自动封底。图中中文和数值显示正常；独立单章中引用key和第3章“??”留待全文引用收敛。最终章节SHA及产物记录见 `ch04-verification.json`。
