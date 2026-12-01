import fs from "node:fs/promises";
import path from "node:path";
import {Presentation,PresentationFile} from "/root/projects/master-thesis/.tools/artifact-authoring/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";
const ROOT="/root/projects/master-thesis/reports/2026-11-05-mobility-partition-scheduling";
const FONT="Noto Sans CJK SC";
const C={ink:"#17364A",body:"#25394A",muted:"#607383",teal:"#167D8D",pale:"#EEF5F7",line:"#C9D7DF",rust:"#AA513B",white:"#FFFFFF"};
const p=Presentation.create({slideSize:{width:1280,height:720}});
function txt(s,x,y,w,h,t,sz=28,color=C.body,bold=false){
 const a=s.shapes.add({geometry:"textbox",position:{left:x,top:y,width:w,height:h},fill:"none",line:{fill:"none",width:0}});
 a.text=t;a.text.style={typeface:FONT,fontSize:sz,color,bold,verticalAlignment:"top",wrap:"square",autoFit:"none",insets:0};return a;
}
function rect(s,x,y,w,h,fill=C.pale,stroke="none"){
 return s.shapes.add({geometry:"rect",position:{left:x,top:y,width:w,height:h},fill,line:{fill:stroke,width:stroke==="none"?0:1}});
}
function base(title,source,note){
 const s=p.slides.add();s.background.fill=C.white;
 txt(s,60,34,1150,65,title,44,C.ink,true);
 rect(s,60,112,1160,2,C.line);
 txt(s,60,669,1100,25,source,16,C.muted);
 txt(s,1178,669,40,25,String(p.slides.items.length).padStart(2,"0"),16,C.muted);
 s.speakerNotes.text=note;return s;
}
function label(s,x,y,t){txt(s,x,y,1120,37,t,28,C.teal,true);}
function table(s,values,x,y,w,h,widths,sz=25){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,columnWidths:widths,values});
 t.borders.assign({style:"solid",fill:C.line,width:1});
 t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({textStyle:{typeface:FONT,fontSize:sz,color:C.body},margins:{top:10,bottom:10,left:13,right:13},anchor:"center"});
 t.cells.block({row:0,column:0,rowCount:1,columnCount:values[0].length}).assign({fill:C.ink,textStyle:{typeface:FONT,fontSize:sz,bold:true,color:C.white}});
 for(let r=1;r<values.length;r++){t.cells.block({row:r,column:0,rowCount:1,columnCount:values[0].length}).fill=r%2?C.pale:C.white;}
 return t;
}
function node(s,x,y,w,h,t,fill=C.pale){const a=rect(s,x,y,w,h,fill,C.line);txt(s,x+10,y+13,w-20,h-20,t,25,C.ink,true);return a;}
function edge(s,a,b,from="right",to="left"){s.shapes.connect(a,b,{kind:(from==="bottom"?"elbow":"straight"),fromSide:from,toSide:to,line:{fill:C.teal,width:2.5},tail:{type:"triangle",width:"med",length:"med"}});}


// 1 Cover
{
const s=p.slides.add();s.background.fill=C.white;
txt(s,65,155,1150,90,"考虑节点移动性的任务分割与并行调度",56,C.ink,true);
rect(s,65,278,1145,3,C.teal);
txt(s,65,328,1130,100,"FedFlas 的移动场景扩展\n基于 Fused-Layer 的多节点任务分割与并行加速",33,C.body);
txt(s,65,495,1130,50,"研究背景与动机 → 问题建模 → 分割调度方法 → 实验",27,C.teal,true);
txt(s,65,637,1100,30,"导师技术讨论 · 2026年11月5日",20,C.muted);
s.speakerNotes.text="本报告以考虑节点移动性的任务分割与并行调度为主题。FedFlas本身是基于Fused-Layer的多节点任务分割与并行加速框架，支持前向和反向路径并行。这里首先解释移动为什么改变分割和分配决策，再给出系统模型、预测和候选调度方法，最后讨论已有实验。完整同步训练步只是本次并行任务的完成判据，服务截止是移动性引入的约束。当前已实现的移动对象是终端ED，AP和ES固定。来源：FedFlas529.pdf第2至8页；chapters.tex第3至4章；用户本轮明确的研究定位。";
}
// 2 Background and motivation
{
const s=base("研究背景与动机","依据：FedFlas 原稿第2–8页；当前初稿第3–4章","FedFlas利用Fused-Layer把Cut与Fusion之间的模型计算分成空间路径，调度到本地或多ES并行执行；前向拼接、反向梯度重构保证任务计算正确。原工作已经考虑资源异构和负载变化，不能把动态带宽本身当作新增贡献。移动引入跨任务阶段的接入变化：四类消息发生时的位置不同，一条慢路径会影响同步，离域会终止尚未完成的任务。研究问题因此是把未来移动期间的执行条件纳入分割粒度与节点分配，而不是单独做一个轨迹预测器。来源：FedFlas529.pdf III–V；方法与数学建模.md；第一研究点基线分析.md。");
txt(s,65,150,1140,110,"FedFlas：将模型中段分成空间路径，分配到本地或多个 ES\n利用前向 / 反向并行、输出融合与梯度重构降低训练时延",30,C.body);
table(s,[["引入移动性","对分割与调度的影响"],["位置持续变化","上传与回传处于不同链路条件，当前最快配置未必持续最快"],["接入点切换","无线暂停可能阻塞某条路径，延长同步等待"],["离开服务域","部分路径完成仍不能形成完整训练结果"]],60,292,1160,250,[260,900],25);
txt(s,65,582,1140,65,"核心问题：如何依据移动信息，联合选择路径数与节点分配？",31,C.teal,true);
}
// 3 System and variables
{
const s=base("系统模型与分割调度变量","依据：当前建模稿；candidates.py、window.py、tasks.py","当前移动的是终端ED，AP和ES固定。终端保存Prefix/Suffix，Middle路径可在本地或ES执行。a=(s,X)，s_c是路径数，x_c,i是相应节点路径数，总和等于s_c。Cut和Fusion按模型预设，输出行分割规则固定，路径按顺序映射。没有任意层划分、自由分割边界、任务优先级或开始时刻优化。调度在此指联合选择分割粒度和节点分配，依赖满足后共享资源执行FIFO。固定参与组的一次同步训练步作为任务单位。来源：方法与数学建模.md；policies/candidates.py；contracts/records.py；simulation/tasks.py。");
label(s,65,150,"移动终端 ED + 固定 AP / ES；任务单位为一组终端的一次同步训练步");
txt(s,65,218,1135,60,"a = (s, X)； 1 ≤ s_c ≤ 5； x_c,i 为非负整数； ∑ᵢ x_c,i = s_c",31,C.ink,true);
table(s,[["项目","具体含义","当前处理"],["分割变量 s","每个终端生成多少条路径","改变空间分割粒度与消息量"],["分配变量 X","各本地 / ES承担多少条路径","改变节点负载与通信去向"],["并行执行","任务依赖 + 共享资源队列","依赖满足后FIFO执行"],["固定边界","Cut / Fusion、分割规则、参与组","本步保持配置；不进行任务迁移"]],60,310,1160,310,[220,465,475],25);
}
// 4 Task model
{
const s=base("Fused-Layer 任务分割与计算模型","依据：FedFlas；LeNet / AlexNet 模型验收与 profile","Fused-Layer分割要求输出索引互不重叠并覆盖全部输出，输入具备完整感受野且可重叠。前向拼接输出；路径参数梯度求和，Cut梯度映射回原坐标后对重叠区域累加。跨终端等batch共享再求平均，不能平均同一终端的路径梯度。LeNet dense-C3/Tanh/AvgPool，61706参数；AlexNet无groups、dropout0、CIFAR10 resize224、10分类。AlexNet多层路径halo3会有中间冗余计算，profile必须逐路径导出。Source: LeNet模型与验收.md；AlexNet模型与验收.md；profiling/lenet.py；chapters.tex第3章。");
table(s,[["任务结构","LeNet / MNIST","AlexNet / CIFAR-10 变体"],["Cut 张量","N × 6 × 14 × 14","N × 192 × 13 × 13"],["模型中段","Conv + Tanh + AvgPool","conv3–conv5 + ReLU"],["Fusion 张量","N × 16 × 5 × 5","N × 256 × 13 × 13"],["空间路径","按5行输出分成1–5条","最多5条；保留3行halo"]],60,153,1160,325,[240,435,485],26);
txt(s,65,520,1140,100,"输出互不重叠；输入保留完整感受野\n前向拼接输出；路径参数梯度求和，Cut重叠区域梯度累加",29,C.teal,true);
}
// 5 Worked split
{
const s=base("分割粒度与通信量：两路径实例","依据：LeNet profile 规则；本页为尺寸与计费算例","取LeNet batch4 float32，s=2，x=(0,1,1)，路径0放ES0、路径1放ES1。Fusion输出[0,2)、[2,5)，对应Cut[0,8)、[4,14)，Cut重叠4行。Cut上传10752与13440字节，Fusion返回2560与3840字节；反向两类激活梯度大小对应相同。前向768000、1152000FLOP，BP按2倍估计。Cut合计24192，较完整18816增加28.57%。本LeNet例前向之和仍1920000，不增加卷积输出计算；AlexNet多层halo另论。四类消息端到端载荷61184字节，不等于全链路累计；中段参数梯度9664字节另外计费。增加路径带来更多并行机会，但收益需与通信和共享资源竞争一起评价。来源：profiling/lenet.py；simulation/tasks.py。");
label(s,65,150,"LeNet，batch = 4，float32；s = 2，X = (本地0，ES0 1，ES1 1)");
table(s,[["工作量","路径0 → ES0","路径1 → ES1"],["Fusion输出行 / Cut输入行","[0,2) / [0,8)","[2,5) / [4,14)"],["Cut 上传 / 梯度返回","10,752 B / 10,752 B","13,440 B / 13,440 B"],["Fusion 返回 / 梯度上传","2,560 B / 2,560 B","3,840 B / 3,840 B"],["中段前向 / 反向 FLOP","768,000 / 1,536,000","1,152,000 / 2,304,000"]],60,213,1160,320,[420,370,370],25);
txt(s,65,565,1140,78,"Cut上传总量增加28.57%；四类消息载荷共61,184 B\n中段参数梯度每份9,664 B，归约与广播按实际消息另计",27,C.teal,true);
}
// 6 Mobility
{
const s=base("节点移动与共享资源约束","依据：mobility/access.py、trajectory.py；thesis_setup.py","任务配置固定后，真实或预测轨迹决定位置速率、AP切换和离域时间。主域1000m正方形，AP边长250m；位置归一化矩形中心距离delta，R=Rpeak[1-(1-eta)delta]，AP峰值10/7Mbps，边缘比例0.5/0.4，骨干100Mbps。任务按累计FLOP或字节推进，资源容量在同一节点/AP/骨干的就绪任务间FIFO分配，不能每条路径各拿整份容量。AP切换无线暂停0.3s后续传剩余字节，原ES计算可继续，任务状态保留，没有自动迁移。首次离域结束全组任务，D=min(t0+B,min tau_c)。公共预算与真实离域分开，策略不能读取真实未来。公开GPS真实，网络参数为假设。来源：当前数学建模稿；mobility/access.py；experiments/thesis_setup.py。");
table(s,[["移动或资源事件","执行模型","对分割调度的影响"],["位置变化","无线速率随位置改变","按传输期间积分评价字节完成时间"],["AP 切换","无线暂停0.3秒后续传","原ES保留状态；计算可继续"],["共享计算 / 网络","同一资源使用FIFO队列","并行路径不能重复占用整份容量"],["首次离开服务域","停止本次全组任务","全部必要结果必须在截止前完成"]],60,158,1160,330,[265,400,495],25);
txt(s,65,531,1140,90,"共同截止 D = min（t₀ + 预算 B，任一必需终端首次离域时刻）\n分割与分配不变，路径所经历的通信条件与等待时间随轨迹改变",28,C.teal,true);
}
// 5
{
const s=base("多路径并行执行与任务完成","依据：simulation/tasks.py；箭头表示依赖，不表示全局串行","冷缓存准备屏障完成后释放Prefix前向。路径输出全部返回，才能执行Suffix前反向。Middle反向完成后分成Cut梯度返回/Prefix反向与中段参数归约/广播两条分支。中段更新等待共享梯度，本地更新同时等待Prefix反向和共享归约。最终屏障等待所有中段更新和终端本地更新。原ES保留执行状态，步内不迁移激活或重划路径。这是仿真逻辑提交，不是已实现真实分布式事务或故障回滚。来源：/root/projects/mfed/code/src/mfedflas/simulation/tasks.py build_tasks。");
const a=node(s,60,155,220,85,"模型准备\nPrefix 前向");
const b=node(s,350,155,250,85,"Cut 上传\nMiddle 前向");
const c=node(s,670,155,250,85,"Fusion 返回\nSuffix 前反向");
const d=node(s,990,155,230,85,"Fusion 梯度\nMiddle 反向");
edge(s,a,b);edge(s,b,c);edge(s,c,d);
const e=node(s,430,315,300,85,"Cut 梯度返回\nPrefix 反向");
const f=node(s,850,315,370,85,"节点内路径梯度和\n协调 ES0 共享归约");
edge(s,d,e,"bottom","top");edge(s,d,f,"bottom","top");
const g=node(s,430,480,300,70,"所有终端本地更新");
const h=node(s,850,480,370,70,"梯度广播与全部中段更新");
edge(s,e,g,"bottom","top");edge(s,f,h,"bottom","top");edge(s,f,g,"left","right");
const end=node(s,60,480,285,70,"全组屏障通过：提交",C.pale);
edge(s,g,end,"left","right");
edge(s,h,end,"bottom","bottom");
txt(s,65,595,1130,48,"全部路径、梯度共享和更新完成，才计为一次任务完成",28,C.teal,true);
}

// 8 Prediction
{
const s=base("历史轨迹驱动的移动情景预测","依据：prediction/kinematic.py；主面板 k = 9，λ = 1","预测器为历史运动残差近邻模型，输出整个窗口的轨迹情景，服务于分割配置评价。训练库只用训练用户，保存0/1/2/4/8/12/20/30/45/60s位移。在线最近10和30秒各拟合二维速度，五维末项是速度模长差。训练标准差下限0.5，距离是标准化五维均方距离。q正比1/(1+d)。预测z_j(u)=z_last+v10(age+u)+lambda[Delta z_j(u)-v_j10*u]。age是最后GPS到释放时刻年龄。验证2/8/20s AP标签Brier含域外选k/lambda，确认面板9/1。保留离域权重；多终端独立边缘分层生成9等权联合情景，种子613，未建模同行相关性。来源：kinematic.py；当前数学建模稿。");
label(s,65,150,"输入：已收到的GPS历史；输出：9条未来轨迹情景及其权重");
txt(s,65,217,1150,72,"5维特征：(v10,x，v10,y，v30,x，v30,y，‖v10‖ − ‖v30‖)",31,C.ink,true);
txt(s,65,270,1140,38,"v10 / v30：最近10 / 30秒分别拟合的二维速度",24,C.body);
txt(s,65,328,1140,58,"近邻权重 q(j) ∝ 1 / [1 + d(j)]；d为标准化特征均方距离",28,C.body);
txt(s,65,408,1140,80,"预测轨迹 = 当前速度外推 + λ × 相似历史轨迹的运动残差",30,C.teal,true);
txt(s,65,520,1140,102,"训练用户建库，验证用户选参；测试未来仅由执行器读取\n每个分割候选共用这些情景，离域情景的权重保留",28,C.body);
}
// 9 Solver
{
const s=base("联合选择分割粒度与节点分配","依据：policies/window.py、candidates.py；当前数学建模稿","对每个候选a=(s,X)及每个轨迹情景运行完整DAG，统计成功Y与损失L_B。失败或拒绝损失为公共预算B，不能用提前离域停止时间冒充更快。P_hat=sum qY，L_hat=sum qL_B，按(-P_hat,L_hat,index)词典序选择，前两项round12位。单终端2ES、s1到5在当前资源下55候选；多终端最多128个共同池。表为构造示例：B4秒，情景权重.6/.4，A1秒成功/失败，P.6L2.2；B2.5/3.5均成功，P1L2.9。风险规则选择B。这里只是候选池内经验情景目标最优，没有概率或全局最优保证。原FedFlas用GWO+PPO；当前采用有限候选回放，不是PPO的新版本。来源：window.py；candidates.py；方法与数学建模.md。");
txt(s,65,150,1140,98,"移动情景调度（风险策略）：逐配置、逐情景回放完整任务\n先最大化成功权重 P̂ = ∑qY，再最小化截尾耗时 L̂ = ∑qLᴮ",30,C.ink,true);
txt(s,65,269,1140,60,"Lᴮ：成功取完整耗时，失败取预算B；最后按固定索引打破并列",26,C.body);
table(s,[["构造示例：B=4秒","情景1（0.6）","情景2（0.4）","P̂ / L̂"],["分割配置 A","1秒完成","失败","0.6 / 2.2秒"],["分割配置 B","2.5秒完成","3.5秒完成","1.0 / 2.9秒"]],60,349,1160,183,[400,255,255,250],25);
txt(s,65,567,1140,78,"当前规则选择B；单终端55候选，多终端最多128个共同候选\n保证范围：给定情景和候选池内的目标最优",27,C.teal,true);
}
// 9
{
const s=base("分割与并行调度流程","依据：实际预测、候选、评分与实验驱动接口","先离线验证模型并导出profile，训练用户建近邻库，验证用户选择预测参数及固定基线。在线输入包括历史、公共预算、资源和缓存及参与组；一次生成共同情景，枚举合法候选，建DAG并逐情景评分，选择后在真实轨迹执行，最终记录成功、失败和资源成本。真实轨迹只在评价器一侧；oracle属于离线诊断。主实验固定10ms比较配置质量，另以max(10ms,wall)支付开销重放；固定原选择不重预测，当前没有实现搜索结束后的滚动在线闭环。来源：experiments/thesis.py、policies/window.py、simulation/scoring.py及native.py。");
label(s,65,150,"离线：模型数值验证与 profile；训练库；验证集选参和强静态配置");
const a=node(s,60,235,330,92,"1  历史 + 预算 + 资源\n固定参与组及缓存");
const b=node(s,475,235,330,92,"2  生成轨迹情景\n共用情景与分割候选");
const c=node(s,890,235,330,92,"3  完整 DAG 回放\n累计成功权重与损失");
edge(s,a,b);edge(s,b,c);
const d=node(s,890,414,330,92,"4  输出路径数与分配\n保持本步执行节点");
const e=node(s,475,414,330,92,"5  真实轨迹执行\n切换、队列与截止");
const f=node(s,60,414,330,92,"6  全组结算与留证\n失败阶段及已耗资源");
edge(s,c,d,"bottom","top");edge(s,d,e,"left","right");edge(s,e,f,"left","right");
txt(s,65,561,1140,78,"搜索耗时也占用服务窗口：另按 max(10ms，实测搜索耗时) 重放\n该重放固定原选择，尚未在搜索结束后重观测、重预测",27,C.rust,true);
}

// 11 Experiments
{
const s=base("实验设计与评价指标","依据：最终研究报告、两模型数值验收与实验协议","实验以任务分割正确性、移动执行效果和调度净收益三个问题展开。两神经网络一步和两步张量等价验证；GeoLife训练960/79人验证576/25人确认198/9新用户，另CV590/113人地区预选。48条件6068窗口条件77330策略记录，不是6068独立GPS窗口；2/4/8终端是构造释放对齐。主资源ED2.4MFLOPS，ES60/90，AP10/7Mbps，骨干100Mbps，切换0.3s，热缓存。公开GPS真实而AP网络假设，CPU/GPU标定为服务器代理。主要指标任务完成率、截尾耗时、失败FLOP/字节和搜索耗时。强静态验证集选配置；持留/恒速/风险同候选池；真实未来池内离线参考。86检查支持实现，未做完整收敛或移动实机部署。来源：20261013T085427-c248215d研究点实验报告；LeNet/AlexNet验收。");
table(s,[["验证问题","实验内容","主要指标"],["分割是否正确","LeNet / AlexNet，一步与两步","前向、梯度、共享更新误差"],["移动下能否完成","198窗 / 9新用户；CV590窗 / 113用户","完成率、耗时、失败成本"],["调度是否有净收益","强静态、持留、恒速、风险、真实未来","统一10ms\n及实测开销对照"]],60,158,1160,276,[270,555,335],25);
txt(s,65,472,1140,154,"主LeNet：ED 2.4，ES 60 / 90 MFLOP/s；AP 10 / 7 Mbps\n公开GPS驱动仿真；AP部署与网络为声明的模型参数\n48条件的6,068条记录复用窗口；多终端为构造并发",28,C.body);
}
// 12 Actual scheduling case
{
const s=base("移动窗口中的实际调度过程","依据：窗口e6173cc6d24ffc11f479ce4b及候选事件日志","来自用户007，20081207031035.plt:78，region07，LeNet batch16B8。一次AP切换，无离域；仅解释流程，不作为总体收益证据。固定ES0候选1是s1,x(0,1,0)，8秒失败。强静态/恒速/风险均选候选3，按候选枚举与事件parameter_sum/es:1可核查为s2,x(0,0,2)，两路径均在ES1，7.839679201完成。因此本例并不证明多ES同时计算或预测增益。配置改变了分割粒度、执行节点与计算通信重叠机会。固定ES0 PrefixFP1.578，Fusion返回1.980879，SuffixFPBP4.337679，MiddleBP4.665858，最后PrefixBP与本地更新未完成。其累计403456链路字节、39956699.7757FLOP；不是端到端载荷。来源：illustrative_case.json；原events/e6173cc6d24ffc11f479ce4b.jsonl.gz；candidates.py枚举规则。");
label(s,65,150,"LeNet batch16，预算8秒；公开轨迹中发生一次AP切换，无离域");
table(s,[["策略 / 配置","任务完成时间","结算结果"],["固定ES0：s=1，X=(0,1,0)","超过8秒","前段反向与本地更新未完成"],["强静态 / 恒速 / 风险\ns=2，X=(0,0,2)","7.839679秒","全部任务完成；三策略选同一配置"]],60,225,1160,230,[480,250,430],25);
txt(s,65,502,1140,120,"两条路径均分配到ES1，体现了分割粒度与执行节点的联合选择\n切换是否延长耗时，取决于当时哪些路径消息占用无线资源\n三策略选同一方案；额外预测收益需结合总体对照判断",27,C.body);
}
// 13 Quantitative results
{
const s=base("实验结果与调度开销","依据：研究点实验报告、paired_effects及native_metrics","统一10ms下新用户batch4B2强静态/风险/oracle188/198；batch16B8均193/198；用户CV风险566/590、静态565/590，配对用户区间含0。风险相对静态截尾耗时改善6.3/23.7ms须扣搜索成本。Python1091.81/1511.46ms，native12.80/16.14ms，计费后完成186/198和193/198。18204次native选择与Python一致是实现加速，不是算法收益。当前条件下强静态接近池内上限，尚无稳定净优势；不能用弱固定ES对照冒充预测信息收益。来源：最终研究点实验报告与native_metrics.json。");
table(s,[["统一10ms的任务完成数","强静态","移动情景调度","池内真实未来"],["新用户 batch4，B=2秒","188/198","188/198","188/198"],["新用户 batch16，B=8秒","193/198","193/198","193/198"],["用户CV batch16，B=8秒","565/590","566/590","566/590"]],60,158,1160,270,[470,220,250,220],26);
txt(s,65,465,1140,163,"风险搜索中位：Python 1.09 / 1.51秒 → 加速后12.80 / 16.14ms\n计入加速后的搜索耗时：完成数186/198与193/198\n强静态已接近池内上限；当前尚未获得稳定净收益",28,C.body);
}
// 14 Conclusion
{
const s=base("研究小结与后续讨论","依据：本次研究定位；当前建模、实现与实验结论","本研究围绕考虑节点移动性的任务分割与并行调度，在FedFlas基于Fused-Layer的机制上进一步考虑整个移动执行期间的状态。分割决定工作量与消息；分配决定计算和通信竞争；轨迹决定链路时变、切换和截止；方法通过历史情景比较候选。当前可支撑模型、实现和评价，并无稳定强基线净优势。进一步研究先提出可验证假设：哪些预先定义的移动/资源条件真正改变最优分割和分配，预测价值能否大于开销。滚动更新、步内重分割和迁移是待扩展范围。来源：当前初稿第4章、研究点实验报告；用户本轮明确研究重心。");
label(s,65,158,"继承：Fused-Layer任务分割、前反向并行和梯度重构");
txt(s,65,237,1140,220,"建模扩展：路径工作量 + 共享资源 + 移动接入与可用时间\n方法扩展：以历史移动情景联合评价分割粒度和节点分配\n实验评价：数值正确性、公开轨迹执行效果和调度成本",31,C.ink,true);
rect(s,60,475,1160,2,C.line);
txt(s,65,518,1140,115,"下一步重点：哪些移动条件会改变最优分割与分配？\n在这些条件下，预测带来的调度收益能否超过求解开销？",30,C.teal,true);
}
await fs.mkdir(ROOT+"/qa/slides",{recursive:true});
await fs.mkdir(ROOT+"/build",{recursive:true});
await (await PresentationFile.exportPptx(p)).save(ROOT+"/build/discussion-draft.pptx");
for(let i=0;i<p.slides.items.length;i++){
 const s=p.slides.items[i];
 const png=await p.export({slide:s,format:"png",scale:1.5});
 await fs.writeFile(ROOT+"/qa/slides/slide-"+String(i+1).padStart(2,"0")+".png",new Uint8Array(await png.arrayBuffer()));
 const layout=await s.export({format:"layout"});
 await fs.writeFile(ROOT+"/qa/slides/slide-"+String(i+1).padStart(2,"0")+".layout.json",await layout.text());
}
console.log("Exported",p.slides.items.length,"slides");
