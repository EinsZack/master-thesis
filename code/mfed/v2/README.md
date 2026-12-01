# M-FedFlas v2：考虑终端移动性的任务分割与并行调度（2026-11-23）

用户于2026-11-23授权按整篇论文的故事逻辑重新设计第四章实验。本目录是新的实验工程，旧工程 `/root/projects/mfed/code`（单步截止成功率设计）保持不变，其LeNet/AlexNet梯度重构数值验证结果移入论文第三章。

## 为什么重做
旧设计中两台ES不绑定位置（任何AP经同一条100 Mbps骨干到达任一ES）、1 km服务域、以步行为主的GeoLife窗口、只评价2–16 s的单步：移动几乎不改变最优配置，强静态等于真实未来参考，无法支撑“考虑移动性的调度”这一研究点。

## 新设计
- 部署（mobisched/system.py）：2×2站点、边长1200 m，每站一台ES（800/500/600/400 GFLOPS），AP边长200 m、无线10–60 MB/s随距离线性下降、切换中断0.1 s；站内1 Gbps，站间回传100 Mbps共享FIFO、每跳5 ms。
- 负载：FedFlas调度器负载表（SplitLeNet/CIFAR10，批64，路径数4/9/16）；每终端候选“本地+至多2台ES”共1635个。
- 训练（mobisched/group.py）：6终端同步训练步，消息在发送时刻按终端所在站点路由，ES与站间链路FIFO竞争，跨终端梯度共享；终端离开2×2服务区域即退出。
- 目标：300 s会话内有效终端步数；报告有效训练吞吐（终端步/服务分钟）。
- 轨迹（mobisched/data.py）：GeoLife 1.3带交通方式标注的69名用户，walk/bike/bus/car(+taxi)，按用户哈希6:2:2划分（有效用户20/5/12）。
- 预测（mobisched/predict.py）：恒速外推；航向坐标系残差kNN（k=9, λ=1, S=5）。
- 方法（mobisched/groupsession.py）：步边界非阻塞决策（实测CPU时间后生效）、前瞻评价{0,T/2}、逐终端最优响应（64候选筛选）、切换判据 (η'−η)T > δη'，重配置δ=0.5 s。

## 复现
```
PY=/root/projects/mfed/code/.venv/bin/python
$PY scripts/prepare_data.py          # data/segments.pkl
$PY scripts/build_library.py         # data/library_train.pkl
$PY scripts/run_group_exp.py val_T '<json>'    # 验证集选T（见logs/val_T.log配置）
$PY scripts/run_group_exp.py main_c6 '<json>'  # 主实验（201组×10方法）
bash scripts/run_sens.sh; bash scripts/run_sens_cv.sh   # 敏感性
$PY scripts/case_trace.py 177        # 案例时间线
$PY scripts/eval_predictor.py        # 预测误差
```
注意：决策CPU时间计入配置生效时刻，故结果对机器负载有轻微依赖（同一组重复运行有效步数可差±1–2）。

## 主要结果（main_c6，201组）
有效训练吞吐：FedFlas-Once 33.15，Periodic 39.57，Reactive 40.48，Nearest-ES 42.27，Reactive-Gain 42.49，M-FedFlas(CV) 43.73，M-FedFlas-HS 43.57，Oracle 43.92。M-FedFlas相对Once +31.9% [27.9, 36.1]，公交/汽车 +45.1%/+43.1%。
