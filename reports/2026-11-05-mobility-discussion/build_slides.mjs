import fs from "node:fs/promises";
import path from "node:path";
import {Presentation,PresentationFile} from "/root/projects/master-thesis/.tools/artifact-authoring/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs";
const ROOT="/root/projects/master-thesis/reports/2026-11-05-mobility-discussion";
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
 txt(s,60,34,1150,65,title,42,C.ink,true);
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

// 1
{
const s=p.slides.add();s.background.fill=C.white;
txt(s,70,60,1100,35,"导师技术讨论  /  2026年11月5日",24,C.teal,true);
txt(s,70,170,1120,160,"移动服务窗口内的\n完整训练步调度",57,C.ink,true);
txt(s,74,370,1110,68,"FedFlas 移动性扩展：建模、预测与配置决策",32,C.body);
txt(s,74,482,1100,100,"继承空间路径和梯度重构\n将“是否在服务截止前形成完整更新”纳入配置评价",29,C.body);
txt(s,74,625,1100,40,"技术实现已完成；相对强静态的稳定净收益尚未证实",25,C.rust,true);
s.speakerNotes.text="开场说明：本次讨论对应大论文第4章，直接承接第3章FedFlas。重点是完整训练步的执行过程如何因移动而改变，不是重新提出空间切分。将技术结构和性能结论分开：当前模型、执行器和策略可复核，但概率方法相对强静态的稳定成功率收益尚未获得证据。配套12页技术文档给出公式、字节账目及代码定位。来源：/root/projects/master-thesis/latex/content/thesis/graduate/chapters.tex，第3至4章；/root/projects/mfed/docs/方法与数学建模.md；20261013T085427-c248215d/研究点实验报告.md。";
}
// 2
{
const s=base("相对上一个研究点的具体扩展","依据：大论文第3、4章；当前数学建模稿","原FedFlas已经处理异构算力、带宽和负载，不能把动态带宽说成全部创新。新问题关注任务执行途中AP变化和首次离域，保留全部路径和共享更新后才计有效产出。配置变量仍是路径数与卸载向量，但评分器、信息结构、目标和实验单位均改变。原调度为GWO和PPO；当前实现采用共同候选池的逐情景完整回放，没有重新训练PPO。来源：chapters.tex第3.5至3.6节、第4.1至4.4节；mfed/docs/方法与数学建模.md。");
table(s,[["角度","FedFlas","移动性扩展"],["优化单位","最慢终端的 epoch 时延","固定参与组的完整同步 step"],["执行评价","FP / BP 两个同步点代价","完整任务DAG及共享资源队列"],["新状态","资源与已分配负载","位置、AP、剩余字节、服务截止"],["配置决策","GWO 路径数 + PPO 卸载","历史轨迹情景 + 共同池回放"],["首要目标","缩短训练执行时间","截止前完整成功，再比较耗时"]],60,155,1160,410,[160,440,560],26);
txt(s,65,595,1150,55,"深入之处：服务可在执行途中结束，局部完成必须接受全组更新屏障检验",27,C.teal,true);
}
// 3
{
const s=base("继承的计算语义与模型","依据：LeNet、AlexNet模型验收文档；任务图源码","三段结构的Prefix和Suffix留在终端，中间段可分配到本地或ES。参数梯度先按路径求和，Cut输入梯度在重叠坐标累加。等批量终端对中段梯度求平均，前后段各自更新。LeNet共61706参数，Tanh、固定平均池化、稠密C3。AlexNet为torchvision无分组、10类、Dropout=0变体，不是原论文ImageNet精度复现。来源：code/docs/LeNet模型与验收.md；AlexNet模型与验收.md；training与profiling源码。");
const a=node(s,60,165,245,115,"终端 Prefix\n生成 Cut 张量");
const b=node(s,400,165,470,115,"Middle 空间路径\n本地或多个 ES 执行");
const c=node(s,965,165,255,115,"终端 Suffix\n融合、损失与反向");
edge(s,a,b);edge(s,b,c);
table(s,[["模型","Cut 张量","Fusion 张量"],["LeNet / MNIST","N × 6 × 14 × 14","N × 16 × 5 × 5"],["AlexNet / CIFAR-10","N × 192 × 13 × 13","N × 256 × 13 × 13"]],60,330,1160,190,[360,400,400],27);
txt(s,65,558,1130,76,"路径参数梯度求和；Cut 重叠梯度按坐标累加\n跨终端共享中段梯度后，全组更新完成才记 1 个有效 step",28,C.body);
}
// 4
{
const s=base("LeNet 两路径的尺寸与通信账目","依据：profiling/lenet.py；手算展开，不是性能实验","设batch=4、float32、s=2、x=(0,1,1)。路径0输出前两行，路径1输出后三行。输出行[a,b)需要输入[2a,2b+4)。输入重叠4行，对应额外上传5376字节。四类路径消息分别是Cut输入、Fusion输出、Fusion梯度、Cut梯度；有效载荷总量61184字节。每条跨ED/ES消息另消耗无线和骨干各一段，所以累计链路字节不等于这一个载荷总数。中段2416参数，每份float32梯度9664字节，共享另计。同一终端同一节点只发一次参数梯度贡献。LeNet该切分前向总FLOP不增加，AlexNet多层halo有额外中间计算，不能概括成所有网络都无冗余。来源：/root/projects/mfed/code/src/mfedflas/profiling/lenet.py、simulation/tasks.py。");
txt(s,65,142,1150,40,"batch = 4，float32，s = 2，x = (本地0，ES0为1，ES1为1)",27,C.teal,true);
table(s,[["项目","路径0","路径1"],["Fusion 输出行","[0, 2)","[2, 5)"],["Cut 输入行","[0, 8)","[4, 14)"],["Cut 上传 / 梯度返回","各 10,752 bytes","各 13,440 bytes"],["Fusion 返回 / 梯度上传","各 2,560 bytes","各 3,840 bytes"],["Middle FP / BP","768,000 / 1,536,000 FLOP","1,152,000 / 2,304,000 FLOP"]],60,207,1160,332,[370,395,395],25);
txt(s,65,570,1130,76,"输入重叠 4 行，Cut 上传增加 28.57%；四类消息合计 61,184 bytes\n中段参数梯度每份 9,664 bytes，共享通信另行计费",27,C.body);
}
// 5
{
const s=base("完整 step 的依赖图","依据：simulation/tasks.py；箭头表示依赖，不表示全局串行","冷缓存准备屏障完成后释放Prefix前向。路径输出全部返回，才能执行Suffix前反向。Middle反向完成后分成Cut梯度返回/Prefix反向与中段参数归约/广播两条分支。中段更新等待共享梯度，本地更新同时等待Prefix反向和共享归约。最终屏障等待所有中段更新和终端本地更新。原ES保留执行状态，步内不迁移激活或重划路径。这是仿真逻辑提交，不是已实现真实分布式事务或故障回滚。来源：/root/projects/mfed/code/src/mfedflas/simulation/tasks.py build_tasks。");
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
txt(s,65,595,1130,48,"同一节点 / AP / 骨干资源使用共享 FIFO；资源容量不重复分配",28,C.teal,true);
}
// 6
{
const s=base("移动怎样改变执行与成功判定","依据：mobility/access.py；已有案例 e6173cc6d24ffc11f479ce4b","服务截止D取公开预算和任一必需终端首次离域的最早时刻，策略不得读取真实离域时刻。恰好截止时完成算成功。AP切换暂停终端无线0.3秒，但服务器计算可继续，原ES保持状态，接入恢复后续传剩余字节。速率随矩形内到中心的归一化最大坐标距离线性下降，峰值10/7Mbps、边缘比例0.5/0.4。主域1000m正方形、AP250m。已有真实轨迹窗口为用户007、20081207031035.plt:78、batch16预算8秒，一次AP变化无离域。弱固定ES0因Prefix反向和本地更新未完而失败；强静态、恒速和风险选同候选，在7.839679秒成功。该案例用于过程解释，不是预测优势证据。来源：illustrative_case.json及原事件日志。");
label(s,65,150,"共同截止 = min（释放时刻 + 预算，任一必需终端首次离域时刻）");
txt(s,65,218,545,126,"域内 AP 切换\n无线暂停后续传剩余字节\n原 ES 继续计算并保留状态",30,C.body);
txt(s,680,218,540,126,"离开整个服务域\n全组试验截止，部分完成计 0\n本地更新也必须在截止前完成",30,C.body);
rect(s,60,385,1160,2,C.line);
label(s,65,414,"已有窗口：一次 AP 变化，预算 8 秒，没有离域");
txt(s,65,474,1150,130,"固定 ES0：通信已大量完成，但本地反向 / 更新未完，失败\n强静态、恒速、风险：同一候选，7.839679 秒完成\n因此，单个成功案例不能证明额外预测信息带来了收益",28,C.body);
}
// 7
{
const s=base("预测器是历史运动残差近邻模型","依据：prediction/kinematic.py；确认面板 k = 9，λ = 1","训练库保存训练用户历史特征和未来0、1、2、4、8、12、20、30、45、60秒相对位移。在线仅看到t0之前采样。最近10秒和30秒各拟合速度，5维特征最后一维是两速度模长的差，而不是二维速度差向量。标准化尺度由训练库拟合，下限0.5。按5维标准化均方距离取k近邻，q正比1/(1+d)。预测轨迹在当前恒速外推上叠加训练近邻偏离恒速的残差。age补偿最后采样到当前释放时刻的年龄。验证集按2/8/20秒AP标签Brier选k和lambda，包括域外标签，主面板9和1。单终端保留9个不等权情景；多终端用独立边缘的9个分层等权联合情景，不建模运动相关性。来源：kinematic.py和当前建模稿。");
label(s,65,150,"输入：只含过去 GPS，最近 10 秒与 30 秒分别拟合速度");
txt(s,65,208,1150,65,"5 维特征：(v10,x，v10,y，v30,x，v30,y，‖v10‖ − ‖v30‖)",31,C.ink,true);
txt(s,65,300,1150,55,"训练库近邻权重：q(j) ∝ 1 / [1 + d(j)]，归一化后和为 1",29,C.body);
label(s,65,389,"预测轨迹 = 当前位置外推 + 相似历史轨迹的恒速残差");
txt(s,65,447,1150,78,"ẑ(j,u) = z(last) + v10 × (age + u) + λ × [Δz(j,u) − v(j,10) × u]",28,C.ink);
txt(s,65,550,1130,86,"输出覆盖整个预算窗口，B ≤ 60 秒；离域情景保留权重\nk、λ 用验证集 Brier 选择；经验权重尚无真实概率校准保证",28,C.body);
}
// 8
{
const s=base("候选配置按成功权重优先选择","依据：policies/window.py；表中为解释目标的构造算例","单终端两ES最多五路径有55个整数分配候选，内存和模型约束过滤；多终端完整空间55的C次方，试验共同池最多128。逐候选逐情景回放完整DAG，P=sum qY，L=sum qLB。失败和拒绝损失取公共预算B，不能用早停止时间当低耗时。排序为(-P,L,index)，前两项保留12位小数处理浮点并列。构造例预算4秒情景权重0.6/0.4：A第一情景1秒成功、另一失败，P0.6、L2.2；B2.5和3.5秒都成功，P1、L2.9。成功优先选择B，期望损失选择A。只保证给定池和经验情景目标最优，不保证真实分布或全空间最优。");
txt(s,65,145,1140,70,"单终端：55 个整数分配候选；多终端：最多 128 个共同候选\n每个候选使用同一情景集合，完整回放全部依赖",28,C.body);
txt(s,65,255,1150,52,"排序：① 预测完整成功权重最大  ② 截尾耗时最小  ③ 固定索引",30,C.teal,true);
table(s,[["解释算例：B = 4秒","情景1（0.6）","情景2（0.4）","成功权重 / 截尾耗时"],["配置 A","1秒成功","失败，损失4秒","0.6 / 2.2秒"],["配置 B","2.5秒成功","3.5秒成功","1.0 / 2.9秒"]],60,350,1160,206,[310,235,235,380],25);
txt(s,65,585,1150,50,"当前规则选择 B；只能保证经验目标的池内最优，不能保证真实全局最优",27,C.body);
}
// 9
{
const s=base("从模型开销到一次完整执行","依据：实际预测、候选、评分与实验驱动接口","先离线验证模型并导出profile，训练用户建近邻库，验证用户选择预测参数及固定基线。在线输入包括历史、公共预算、资源和缓存及参与组；一次生成共同情景，枚举合法候选，建DAG并逐情景评分，选择后在真实轨迹执行，最终记录成功、失败和资源成本。真实轨迹只在评价器一侧；oracle属于离线诊断。主实验固定10ms比较配置质量，另以max(10ms,wall)支付开销重放；固定原选择不重预测，当前没有实现搜索结束后的滚动在线闭环。来源：experiments/thesis.py、policies/window.py、simulation/scoring.py及native.py。");
label(s,65,150,"离线：模型数值验证与 profile；训练库；验证集选参和强静态配置");
const a=node(s,60,235,330,92,"1  历史 + 预算 + 资源\n固定参与组及缓存");
const b=node(s,475,235,330,92,"2  生成轨迹情景\n共用情景与候选池");
const c=node(s,890,235,330,92,"3  完整 DAG 回放\n累计成功权重与损失");
edge(s,a,b);edge(s,b,c);
const d=node(s,890,414,330,92,"4  选择路径配置\n保持本步执行节点");
const e=node(s,475,414,330,92,"5  真实轨迹执行\n切换、队列与截止");
const f=node(s,60,414,330,92,"6  全组结算与留证\n失败阶段及已耗资源");
edge(s,c,d,"bottom","top");edge(s,d,e,"left","right");edge(s,e,f,"left","right");
txt(s,65,561,1140,78,"搜索耗时也占用服务窗口：另按 max(10ms，实测搜索耗时) 重放\n该重放固定原选择，尚未在搜索结束后重观测、重预测",27,C.rust,true);
}
// 10
{
const s=base("证据范围与实验设置","依据：最新研究报告、数据审计、两模型数值验收","三种证据需分清：真实张量验证空间计算语义；公开GPS驱动抽象时延仿真；本服务器CPU/GPU标定仅作计算代理。确认集198窗9新用户，五折590窗113用户地区预选；跨条件重复不是独立样本。48条件6068窗口条件77330策略记录。2/4/8终端均构造释放对齐，不能说真实同时移动。86项回归、无线积分细化和评分器/引擎一致性支持工具可信，不直接支持方法性能优势。没有完整收敛或真实移动无线部署。来源：研究点实验报告.md；开发计划12节；模型验收。");
table(s,[["证据","已做内容","能支持的判断"],["模型正确性","LeNet / AlexNet，一步与两步","空间切分、梯度、共享更新一致"],["移动输入","198窗 / 9新用户；CV 590窗 / 113用户","公开GPS驱动的窗口内完成评价"],["系统实现","86项回归、积分细化、事件核验","依赖与资源推进可复查"],["资源来源","主场景假设 + 服务器计算代理","不能等同目标终端无线实测"]],60,158,1160,334,[210,495,455],25);
txt(s,65,535,1140,96,"主LeNet：终端 2.4 MFLOP/s，ES 60 / 90 MFLOP/s\nAP峰值 10 / 7 Mbps，骨干 100 Mbps，切换暂停 0.3 秒\n48 条件的 6,068 条记录不是 6,068 个独立移动样本",27,C.body);
}
// 11
{
const s=base("强静态已达到多个条件的池内成功上限","依据：20261013T085427-c248215d 研究报告及 native_metrics.json","表中均为统一10ms延迟的配置质量比较。新用户LeNet batch4预算2秒，强静态/风险/oracle都是188/198；batch16预算8秒都是193/198。CV batch16预算8秒风险566而静态565，整用户簇区间含0。统一10ms下截尾耗时改善约6.3和23.7ms，必须支付搜索开销。Python中位1091.81和1511.46ms；native12.80和16.14ms，支付后风险186/198与193/198。18204次选择完全一致，说明实现加速不等于新决策算法。当前不能声称稳定净完成率提升。");
table(s,[["统一 10ms 的完成数","强静态","风险","池内真实未来"],["新用户 batch4，B=2秒","188/198","188/198","188/198"],["新用户 batch16，B=8秒","193/198","193/198","193/198"],["用户CV batch16，B=8秒","565/590","566/590","566/590"]],60,158,1160,270,[500,220,220,220],27);
label(s,65,465,"调度开销必须扣除");
txt(s,65,521,1140,110,"风险搜索中位：Python 1.09 / 1.51秒，加速后 12.80 / 16.14ms\n支付加速后开销：风险完成数为 186/198 与 193/198\n18,204 次选择与 Python 一致；尚无稳定强基线净收益",27,C.body);
}
// 12
{
const s=base("讨论重点：贡献定位与下一步科学问题","依据：当前初稿、最新实验结论；配套文档含完整来源与代码定位","建议贡献表述为：在空间路径并行和梯度重构基础上，建立移动服务窗口内完整同步训练步执行模型，设计历史轨迹情景驱动截止风险配置方法，通过强基线和真实未来参考分析可完成性与净收益边界。可与导师讨论是否接受建模和边界分析为当前章节重心，还是要求进一步性能型算法贡献。若继续，应预先提出可证伪假设，冻结样本协议，确认oracle相对静态有足够空间且收益超过调度成本；不能依据测试结果筛窗。滚动控制、步内迁移、实机移动无线和完整收敛均是新范围，不是已完成内容。来源：chapters.tex第4.7节；研究点实验报告；开发计划12节。");
txt(s,65,162,1140,100,"可支撑的技术贡献",36,C.teal,true);
txt(s,65,224,1130,105,"完整训练步的移动执行建模；历史情景与截止风险配置方法\n明确的张量 / 消息 / 资源账目，以及强对照下的收益边界",31,C.body);
rect(s,60,355,1160,2,C.line);
txt(s,65,395,1140,52,"需要导师判断",34,C.ink,true);
txt(s,65,466,1140,160,"1  当前章节以建模与有效性分析为重心，还是继续追求性能型贡献\n2  是否扩展到搜索结束后重观测、重规划的滚动控制\n3  新实验先验证信息价值和开销门槛，再决定是否增加预测复杂度",29,C.body);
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

