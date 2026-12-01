import fs from 'node:fs/promises';
import {Presentation,PresentationFile} from '/root/projects/master-thesis/.tools/artifact-authoring/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const ROOT='/root/projects/master-thesis/reports/2026-11-05-mobility-partition-scheduling-detailed';
const FONT='Noto Sans CJK SC';
const C={ink:'#17364A',body:'#25394A',muted:'#657784',teal:'#167D8D',pale:'#EEF5F7',line:'#C9D7DF',rust:'#AA513B',sand:'#F8EEE8',white:'#FFFFFF',blue:'#4075AD'};
const p=Presentation.create({slideSize:{width:1280,height:720}});
const em=JSON.parse(await fs.readFile(ROOT+'/assets/equations-meta.json','utf8'));
const es=JSON.parse(await fs.readFile(ROOT+'/assets/equations.json','utf8'));
const eb={};for(const id of Object.keys(em)) eb[id]=new Uint8Array(await fs.readFile(ROOT+'/assets/eq-'+id+'.png'));
const cases=JSON.parse(await fs.readFile(ROOT+'/assets/case-timeline.json','utf8'));
function text(s,x,y,w,h,t,size=27,color=C.body,bold=false){const q=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});q.text=t;q.text.style={typeface:FONT,fontSize:size,color,bold,verticalAlignment:'top',wrap:'square',autoFit:'none',insets:0};return q;}
function box(s,x,y,w,h,fill=C.pale,stroke='none'){return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:stroke,width:stroke==='none'?0:1.2}});}
function rule(s,x,y,w){box(s,x,y,w,1.5,C.line);}
function node(s,x,y,w,h,t,sz=24,fill=C.pale){let q=box(s,x,y,w,h,fill,C.line);text(s,x+12,y+10,w-24,h-16,t,sz,C.ink,true);return q;}
function edge(s,a,b,from='right',to='left',color=C.teal){return s.shapes.connect(a,b,{kind:(from==='right'&&to==='left')?'straight':'elbow',fromSide:from,toSide:to,line:{fill:color,width:2.5},tail:{type:'triangle',width:'med',length:'med'}});}
function line(s,x1,y1,x2,y2,color=C.teal,width=2){return s.shapes.add({geometry:'connector',position:{left:x1,top:y1,width:x2-x1,height:y2-y1},line:{fill:color,width}});}
function base(title,source,notes=''){let s=p.slides.add();s.background.fill=C.white;text(s,55,32,1170,62,title,40,C.ink,true);rule(s,55,110,1170);text(s,55,673,1110,24,source,15,C.muted);text(s,1180,673,50,24,String(p.slides.items.length).padStart(2,'0'),16,C.muted);s.speakerNotes.text=notes+'\n来源：'+source;return s;}
function heading(s,x,y,t,w=1140){text(s,x,y,w,40,t,28,C.teal,true);}
function eq(s,id,x,y,w,h){const m=em[id];const scale=Math.min(w/m.width,h/m.height);const dw=m.width*scale,dh=m.height*scale;s.images.add({blob:eb[id],contentType:'image/png',alt:es[id],fit:'contain',position:{left:x,top:y+(h-dh)/2,width:dw,height:dh}});}
function note(s,t,y=611,color=C.teal){text(s,60,y,1160,50,t,24,color,true);}
function alg(s,x,y,w,lines,size=23,dy=33){for(let i=0;i<lines.length;i++){text(s,x,y+i*dy,35,dy,String(i+1).padStart(2,'0'),size-2,C.muted);text(s,x+50,y+i*dy,w-50,dy,lines[i],size,C.body);}}
function table(s,values,x,y,w,h,widths,size=24){const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,columnWidths:widths,values});t.borders.assign({style:'solid',fill:C.line,width:1});t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({textStyle:{typeface:FONT,fontSize:size,color:C.body},margins:{top:9,bottom:9,left:13,right:13},anchor:'center'});t.cells.block({row:0,column:0,rowCount:1,columnCount:values[0].length}).assign({fill:C.ink,textStyle:{typeface:FONT,fontSize:size,color:C.white,bold:true}});return t;}
// 01
{let s=p.slides.add();s.background.fill=C.white;text(s,62,138,1160,150,'考虑节点移动性的\n任务分割与并行调度',57,C.ink,true);box(s,62,328,1155,3,C.teal);text(s,62,370,1140,92,'FedFlas 的移动场景扩展\nFused-Layer 任务模型、联合决策与执行算法',32,C.body);text(s,62,525,1140,55,'背景与动机  /  建模  /  方法  /  实验',27,C.teal,true);text(s,62,641,1140,30,'导师技术讨论 · 2026年11月5日 · 建模与算法详解版',19,C.muted);s.speakerNotes.text='用户指定标题。研究主体是考虑真实终端移动的空间任务分割和多节点并行调度。完整同步训练步作为完成判据，服务截止作为约束。以下公式与伪代码对应当前服务器实现；并非新增算法或补造实验。';}
// 02
{let s=base('从 FedFlas 的并行加速，扩展到移动期间的配置选择','FedFlas529.pdf 第3–8页；当前初稿第3–4章；第一研究点基线分析.md','原工作已处理异构资源和动态负载，不能把带宽变化本身当成新贡献。移动扩展关注四类消息在不同位置和接入状态下执行以及完整任务的同步约束。原算法GWPPO与当前有限候选情景回放的求解方式不同。');heading(s,60,145,'继承：Fused-Layer 将 Middle 分成空间路径，利用本地与多个 ES');let a=node(s,60,205,280,80,'分割粒度 s\n路径计算量、halo'),b=node(s,440,205,320,80,'节点分配 X\n计算并行与资源竞争'),c=node(s,860,205,360,80,'融合与梯度重构\n保持一次训练计算正确');edge(s,a,b);edge(s,b,c);rule(s,60,325,1160);heading(s,60,354,'移动新增：一次决策要覆盖上传、回传和反向传播的全过程');text(s,65,417,1140,145,'位置变化：同一条路径的上传与回传可能经历不同速率。\nAP 切换：无线暂停发生在哪个阶段，决定是否阻塞关键路径。\n服务域离开：必须在所有必要终端可服务时完成本次任务。',28);note(s,'研究问题：依据历史移动信息，联合决定分成几条路径、各节点承担几条。');}
// 03
{let s=base('系统模型：决策变量是路径数与节点分配','policies/candidates.py；contracts/records.py；simulation/tasks.py','终端移动，AP和ES固定。x的槽位顺序为本地、ES0、ES1；路径按空间序号依次分配。固定Cut/Fusion、分割规则和组成员。配置在本步内不变；启动时间由FIFO执行器产生。');eq(s,'action',60,132,1160,96);let ed=node(s,60,266,255,130,'移动终端 c\nPrefix / Suffix\n本地 Middle 路径',25),ap=node(s,380,290,205,78,'当前接入 AP',25),bb=node(s,670,290,220,78,'共享骨干',26),es0=node(s,995,235,220,78,'固定 ES0',26),es1=node(s,995,383,220,78,'固定 ES1',26);edge(s,ed,ap);edge(s,ap,bb);edge(s,bb,es0);edge(s,bb,es1);text(s,60,424,900,48,'AP改变后，经共享骨干继续访问原执行ES。',25);text(s,60,490,1150,93,'s_c：终端 c 的路径数；x_ci：在本地或 ES i 上的路径数。\nπ_c(p)：由 X 确定第 p 条路径的执行节点。',28);note(s,'配置决定任务图与资源竞争；FIFO 规则确定具体开始、暂停和完成时刻。');}
// 04
{let s=base('空间路径模型：输出分开，输入保留完整感受野','profiling/lenet.py；training/reconstruction；初稿第3章','O是输出条带，U是其完整感受野。R_p是从原Cut抽取路径输入的算子，转置表示梯度映射回原坐标并对重叠区域累加。不能平均同一终端不同路径的参数梯度。等batch终端的平均在跨终端共享时执行。');eq(s,'partition',60,133,1160,78);text(s,60,225,320,36,'Cut 输入（可重叠）',25,C.teal,true);text(s,500,225,300,36,'路径计算',25,C.teal,true);text(s,930,225,285,36,'Fusion 输出',25,C.teal,true);let a=node(s,60,278,310,75,'U₀：完整感受野',25),b=node(s,60,386,310,75,'U₁：完整感受野',25),c=node(s,495,278,270,75,'Middle path 0',25),d=node(s,495,386,270,75,'Middle path 1',25),e=node(s,915,278,300,75,'O₀：前一段输出行',25),f=node(s,915,386,300,75,'O₁：后一段输出行',25);edge(s,a,c);edge(s,b,d);edge(s,c,e);edge(s,d,f);eq(s,'gradient',60,495,1160,76);note(s,'Rₚ 抽取路径输入；Rₚᵀ 将梯度放回原坐标，重叠部分相加。');}
// 05
{let s=base('使用的训练模型与任务边界均明确固定','LeNet模型与验收.md；AlexNet模型与验收.md；model profiles','LeNet是dense C3/Tanh/AvgPool变体，总61706参数；非1998原始稀疏C3。AlexNet无groups，dropout=0，10类，CIFAR10 resize224。两模型均按输出行分1到5路径，AlexNet中间层halo引入冗余计算；不可以直接把全网络FLOP除路径数。');heading(s,60,145,'LeNet：MNIST 32×32，61,706 参数');let a=node(s,60,205,250,110,'Prefix\nConv / Tanh / Pool',24),b=node(s,425,205,430,110,'Middle\nConv 6→16，k=5 / Tanh / Pool2',23),c=node(s,970,205,250,110,'Suffix\n400→120→84→10',24);edge(s,a,b);edge(s,b,c);text(s,60,335,1160,50,'Cut：N×6×14×14                         Fusion：N×16×5×5',27,C.ink,true);heading(s,60,410,'AlexNet 变体：CIFAR-10 resize 224×224');text(s,60,469,1160,89,'Cut：N×192×13×13；Middle：conv3–conv5 + ReLU\nFusion：N×256×13×13；三层卷积需保留 3 行 halo',27);note(s,'两模型逐路径导出 FLOP、四类消息字节和内存；分割数范围均为 1–5。');}
// 06
{let s=base('LeNet 两路径实例：分割如何改变 FLOP 与消息量','profiling/lenet.py；本页为尺寸推导，N=4、float32、s=2','x=(0,1,1)，路径分别放ES0和ES1，仅为任务尺寸算例，不是实际日志案例。每条Cut及其梯度相同字节；Fusion及其梯度相同字节。MAC=2 FLOP，BP=2FP。未计激活pool等算子开销。参数梯度每份9664B需另计。');eq(s,'regions',60,133,1160,60);text(s,60,209,560,160,'路径 0 → ES0\nCut 8行：10,752 B\nFusion 2行：2,560 B\nFP 768,000；BP 1,536,000 FLOP',25);text(s,665,209,555,160,'路径 1 → ES1\nCut 10行：13,440 B\nFusion 3行：3,840 B\nFP 1,152,000；BP 2,304,000 FLOP',25);rule(s,60,395,1160);eq(s,'bytes',60,414,1160,58);eq(s,'flops',60,486,1160,62);text(s,60,570,1160,79,'b=4 B/元素；Cut 共24,192 B，比完整输入18,816 B增加28.57%。\n四类路径消息端到端载荷共61,184 B；参数梯度归约/广播另计。',25,C.teal,true);}
// 07
{let s=base('内存可行域：先预约张量、参数和归约空间','policies/candidates.py::memory_usage / validate_plan','Mclient来自模型profile，Acp是保守activation bytes，P为一份middle参数字节。每个持有节点额外2P参数及梯度空间；协调ES0无论是否有路径都预约(Q+1)P。Q为每个终端的不同目的节点数求和，不是路径总数。此约束是保守预约而非张量分配器实测峰值。');eq(s,'memory',60,140,1160,100);eq(s,'partials',60,252,1160,75);text(s,60,355,1160,145,'Mᶜˡⁱᵉⁿᵗ：每个终端常驻状态；A_cp：该路径的激活、梯度与传输副本。\nP：一份 Middle 参数的字节数；H(a)：至少承担一条路径的节点集合。\nQ(a)：所有“终端—执行节点”部分梯度的份数。',26);let a=node(s,60,535,320,65,'枚举分割与分配',25),b=node(s,480,535,320,65,'累计每节点预约量',25),c=node(s,900,535,320,65,'超出容量则过滤',25);edge(s,a,b);edge(s,b,c);}
// 08
{let s=base('移动接入模型：位置决定速率，切换只暂停无线','mobility/access.py::wireless_rate / World；thesis_setup.py','声明的距离速率模型，并非实测信道。服务域1000×1000m，AP边长250m；Rpeak交替10/7Mbps，eta .5/.4，backbone100Mbps。位置按GPS线性插值，精确定位边界事件。切换期间剩余字节保留，计算和原ES状态继续。');eq(s,'delta',60,138,1160,85);eq(s,'rate',60,239,1160,65);eq(s,'radio',60,331,760,125);text(s,850,333,365,135,'a_c(t)：当前 AP\n(m_x,m_y)：AP中心\n(h_x,h_y)：覆盖半宽',25);rule(s,60,491,1160);text(s,60,516,1160,100,'服务域1000×1000 m，AP边长250 m；峰值10/7 Mbps，边缘比例0.5/0.4。\n每次切换暂停0.3 s；剩余字节续传，ES计算与已有状态保留。',26);}
// 09
{let s=base('共享资源与依赖约束：时延由累计工作量决定','simulation/engine.py；scoring.py；任务工作量来自profile','r_j为依赖满足时刻，f_j完成时刻；u选择是否在资源上服务，rho为任务当前资源，radio的rho随AP变化。一个资源同时只有一个任务获得整份速率。FIFO按ready_at与建图序号排序，每个事件重新分配。任务无需全局串行，只有同资源竞争。计算单位FLOP、传输单位B。');eq(s,'ready',60,133,1160,75);eq(s,'capacity',60,221,1160,70);eq(s,'work',60,310,1160,80);text(s,60,415,1160,70,'W_j：任务 FLOP 或字节；μ_j：FLOP/s 或 B/s；ρ_j(t)：所用资源。',26);let a=node(s,60,510,330,82,'计算资源\n每个 ED / ES 一份容量',24),b=node(s,475,510,330,82,'无线资源\n同 AP 的上下行共用',24),c=node(s,890,510,330,82,'骨干资源\n全部消息共享半双工',24);text(s,60,615,1160,37,'每个资源按（就绪时刻，建图序号）选择首个可服务任务。',24,C.teal,true);}
// 10
{let s=base('任务 DAG ①：前向融合与多路径反向','simulation/tasks.py::build_tasks','本页用两条路径展示泛化的路径依赖。Suffix必须等待所有Fusion返回；MiddleBP必须等待Suffix反向生成对应Fusion梯度。反向结束再分两支在下一页。图中省略链路展开：ED->ES为无线上传+骨干，ES->ED为骨干+无线下载，同节点是零字节依赖。冷缓存准备是Prefix前向的共同前驱。');text(s,60,138,1160,45,'冷缓存先上传中段参数；热缓存直接通过准备屏障。',25);let pre=node(s,60,253,160,150,'Prefix\n前向',28),suf=node(s,688,253,155,150,'Suffix\n前向+反向',25);for(let q=0;q<2;q++){let y=211+q*240;let u=node(s,265,y,125,83,'Cut\n上传',23),fp=node(s,426,y,130,83,'Middle\n前向',23),ret=node(s,585,y,85,83,'输出\n返回',22),g=node(s,883,y,130,83,'Fusion\n梯度上传',22),bp=node(s,1058,y,160,83,'Middle\n反向',23);edge(s,pre,u);edge(s,u,fp);edge(s,fp,ret);edge(s,ret,suf);edge(s,suf,g);edge(s,g,bp);text(s,265,y-36,330,30,'路径 '+q,21,C.teal,true);}text(s,60,586,1160,65,'反向后还有 Cut 梯度返回；中段参数梯度另走归约/广播分支。\n同节点消息仅保留依赖；跨节点消息按无线、骨干逐段计费。',24,C.teal,true);}
// 11
{let s=base('任务 DAG ②：梯度重构、共享与更新','simulation/tasks.py；training/step.py','每终端同节点的路径参数梯度先求和再发送一份P字节消息，协调ES0跨终端等batch平均。本地更新前驱是PrefixBP和shared_gradient_reduce，非广播。middle更新必须等待广播（协调本节点为零字节）。最终全组屏障等待全部更新。此逻辑提交不声称已实现分布式事务。');eq(s,'gradshare',60,134,1160,80);let a=node(s,60,281,200,100,'每条路径\nMiddle 反向',25),b=node(s,330,244,310,82,'全部 Cut 梯度返回\n累加重叠区域',23),c=node(s,720,244,215,82,'Prefix 反向',25),d=node(s,1010,244,210,82,'本地更新',25),e=node(s,330,433,310,82,'节点内求和后发送\nES0 收齐并归约',23),f=node(s,720,433,215,82,'共享梯度广播',24),g=node(s,1010,433,210,82,'中段更新',25);edge(s,a,b);edge(s,b,c);edge(s,c,d);edge(s,a,e);edge(s,e,f);edge(s,f,g);edge(s,e,d,'top','bottom',C.rust);text(s,654,349,550,44,'本地更新同时等待归约完成',21,C.rust,true);note(s,'最终屏障：全部终端本地更新 + 所有中段持有节点更新，均完成才提交。',596);}
// 12
{let s=base('联合优化：先完成权重，再比较含失败的耗时','policies/window.py::result_loss / evaluate / choose','D为首次离域与预算的较早者，tau在每情景中计算；策略不知道实际未来。L失败取公共预算而非提前停止时间。按完整组回放再加权，不平均单终端耗时。P和L代码round12位后按索引打平。拒绝计入失败分母。只在有限候选池与经验情景内最优。');eq(s,'deadline',60,132,1160,72);eq(s,'loss',60,218,850,106);text(s,930,235,280,85,'失败统一计 B，\n早离域不记为更快。',23,C.rust,true);eq(s,'scores',60,350,1160,80);eq(s,'opt',60,453,1160,87);text(s,60,568,1160,72,'约束包括：整数路径分配、模型支持、内存、依赖、共享资源与服务截止。\n所有候选共用同一组预测轨迹；每条情景先回放整个参与组。',25,C.teal,true);}
// 13
{let s=base('方法总览：轨迹情景连接任务模型与配置评分','prediction/kinematic.py；policies/window.py；simulation/scoring.py','离线模型数值验证后导出profile，训练轨迹库与验证选参；在线只读历史观察和公开预算等，不读取真实未来。每候选建图一次，多情景重复评分。执行阶段用真实轨迹评价固定选择。原FedFlas的GWPPO不在本实现中。');let a=node(s,60,165,330,95,'离线任务 profile\n张量尺寸、FLOP、内存',24),b=node(s,475,165,330,95,'离线移动库\n历史特征、未来残差',24),c=node(s,890,165,330,95,'验证选参\nk、λ 与强静态配置',24);let d=node(s,60,351,330,97,'历史观测 + 预算 B\n资源、缓存、参与组',24),e=node(s,475,351,330,97,'候选 (s,X) + 共同情景\n展开完整任务 DAG',24),f=node(s,890,351,330,97,'逐候选 × 逐情景评分\n成功权重、截尾耗时',24);edge(s,a,e,'bottom','top');edge(s,b,e,'bottom','top');edge(s,c,f,'bottom','top');edge(s,d,e);edge(s,e,f);let g=node(s,475,553,330,65,'输出最优分割与分配',24),h=node(s,890,553,330,65,'真实轨迹执行与留证',24);edge(s,f,g,'bottom','top');edge(s,g,h);text(s,60,540,350,90,'预测用于评价配置；\n一次回放不运行神经网络。',23,C.teal,true);}
// 14
{let s=base('预测模型①：速度特征检索相似历史窗口','prediction/kinematic.py::features / fit / Library.forecast','近120秒历史用于观察；速度分别用末端10秒和30秒最小二乘拟合，少于两个点回退零。第5维是速度模长差。特征尺度仅train拟合下限.5，取标准化均方距离最小k条。经验相似度权重不等于校准真实概率。');eq(s,'velocity',60,140,1160,102);eq(s,'features',60,270,1160,69);eq(s,'knn',60,369,1160,104);text(s,60,510,1160,120,'I_h：最后已收到 GPS 样本之前 h 秒的观测；不足两个点则速度取0。\n尺度只由训练用户拟合，检索最近 k 条训练记录，再归一化相似度权重。\n第5维是两段速度的模长之差，用于区分近期加速或减速。',25);}
// 15
{let s=base('预测模型②：恒速外推 + 历史残差，输出整条情景','prediction/kinematic.py::Library.forecast；预测验证记录','训练位移0,1,2,4,8,12,20,30,45,60秒线性插值；age为最后收到观测距释放时刻时长。lambda残差混合。多终端独立边缘假设，9个分层分位点每终端独立排列seed613，q=1/9，保留outside情景。σ_c为0到8的独立置换。');eq(s,'forecast',60,139,1160,130);text(s,60,290,1160,90,'age=t₀−t_last；Δzⱼ(u) 来自训练近邻；残差在预设时间点间线性插值。\n验证 k∈{1,3,5,9}、λ∈{0,0.5,1}，主确认面板选择 k=9、λ=1。',25);heading(s,60,407,'多终端：从各终端的边缘情景构造 9 个联合情景');eq(s,'joint',60,448,1160,108);text(s,60,567,1160,78,'σ_c 是 0…8 的独立随机排列（种子613）；按累计权重取近邻轨迹。\n域外情景保留原权重；完整组共用一个截止，不能先平均各终端结果。',24,C.teal,true);}
// 16
{let s=base('Algorithm 1：生成分割与分配候选池','policies/window.py::pool；policies/candidates.py::compositions','当前两个ES下每终端55选项。全积不超过128才全枚举，否则先55同构选项，独立随机混合补到128，固定种子613。最后内存过滤所以实际可少于128。当前范围保证同构选项数小于128，不对任意模型参数声称上限规则。每条路径由空间序号到槽位固定映射。');eq(s,'count',60,133,1160,85);alg(s,60,250,1160,[
'输入：模型 profile、终端集合 C、E 个 ES、候选上限 K=128',
'O ← {(s,x) : s 为模型支持路径数，x 为 E+1 项非负整数，Σx=s}',
'if Pow(|O|,|C|) ≤ K:  L ← O 的 |C| 重笛卡尔积',
'else:  L ← 所有终端使用相同 (s,x) 的同构配置',
'    使用种子613，各终端独立抽取一个 O 中选项',
'    将未重复的混合配置加入 L，直到 |L|=K',
'对每个配置，按本地、ES0、ES1的槽位顺序映射路径',
'累计节点内存预约量；删除任一节点超容量的配置',
'输出 A；若 A 为空则返回拒绝，并计入失败统计'
],23,35);note(s,'多终端仅搜索这个共同池；内存过滤后候选数可能少于128。',607);}
// 17
{let s=base('Algorithm 2：逐候选、逐情景选择联合配置','policies/window.py::evaluate / choose；simulation/tasks.py','每候选只建一次完整DAG，各候选用同一scenarios，world可预建。work_proxy记录FLOP+8bytes但不参与risk优化。主比较delay .01。计入实测delay时固定原选择重放，没有二次预测。');alg(s,60,143,1160,[
'输入：历史 H、预算 B、profile、环境资源、缓存状态',
'Ω ← Forecast(H,B)；A ← CandidatePool(profile,env)',
'为每个情景构造接入变化、切换区间和截止 Dω',
'for a in A:',
'    G_a ← BuildTasks(profile,a,cache)；P_a ← 0；L_a ← 0',
'    for (qω,Zω) in Ω:',
'        r ← RolloutFIFO(G_a,Zω,B,d)',
'        P_a ← P_a + qω·1[r完成]',
'        L_a ← L_a + qω·(r完成 ? r完成时刻−t₀ : B)',
'    key_a ← (−round(P_a,12), round(L_a,12), index(a))',
'a* ← argmin key_a；输出每终端路径数 s_c 与节点分配 x_c',
'按 a* 执行；记录实际成败、剩余任务、FLOP、链路字节'
],23,37);note(s,'一轮预测供所有候选复用；FLOP与字节成本留作诊断，不参与当前选择目标。',612);}
// 18
{let s=base('Algorithm 3：FIFO 事件推进与移动速率积分','simulation/engine.py::execute；scoring.py::score_tasks','算法是代码的可读化。初始t=min(D,t0+d)。先闭包处理零工作量屏障，截止同刻可完成的屏障仍处理。FIFO逐事件按ready_at和序号重选；计算/网络可并行且不超资源。速率在integration cell冻结；AP/轨迹/暂停边界精确。评分器计算独占阶段跳过无用无线tick，同语义。');alg(s,60,142,1160,[
'初始化 t=min(D,t₀+d)，各任务剩余量 w_j=W_j，完成集为空',
'闭包处理：前驱全完成且 w_j=0 的任务，标为完成',
'若全图完成则成功；若 t≥D 则失败',
'更新当前 AP、切换状态与本积分区间的传输速率',
'按（就绪时刻，建图序号）遍历任务，每个资源选首个可服务任务',
'确定下一时刻 t⁺，只推进实际占用资源的任务',
'更新剩余工作量；令 t←t⁺；返回第2行'
],23,34);eq(s,'event',60,397,1160,80);eq(s,'advance',60,492,1160,65);text(s,60,585,1160,60,'t_boundary 包括AP/轨迹折点和切换结束；t_tick控制速率积分近似。\n共享资源上的等待由队列产生，不能再额外叠加一个固定同步等待项。',23,C.teal,true);}
// 19 timeline drawn from aggregated raw resource segments
{let s=base('真实执行时间线：分割、队列和切换如何共同作用','原始事件 e6173cc6d24ffc11f479ce4b；candidate 3；非新增实验','用户007，20081207031035.plt:78，region07，LeNet batch16B8。强静态/恒速/风险均选s2 x=(0,0,2)，两路径均ES1。切换6.51396到6.81396期间PrefixBP，已无无线任务，因此并不阻塞本例。候选1单ES0超过8s未完成。全时间与放大图均直接取原segments合并，原始hash见manifest。');text(s,60,137,1160,43,'LeNet batch16，B=8 s；s=2，X=(0,0,2)，两路径均在ES1。',25,C.ink,true);
const data=cases.find(x=>x.candidate_index===3);const rows=[['client:0','ED计算'],['es:1','ES1计算'],['radio','AP无线'],['backbone','骨干']];
function timeline(x,y,w,h,t0,t1,labels=true){let rowH=h/4;for(let i=0;i<rows.length;i++){let yy=y+i*rowH;line(s,x,yy+rowH-4,x+w,yy+rowH-4,C.line,1);if(labels)text(s,60,yy+5,118,rowH,rows[i][1],20,C.muted);for(let seg of data.segments){let match=rows[i][0]==='radio'?seg.kind==='radio':seg.resource===rows[i][0];if(!match||seg.end_s<=t0||seg.start_s>=t1)continue;let st=Math.max(t0,seg.start_s),en=Math.min(t1,seg.end_s),xx=x+(st-t0)/(t1-t0)*w,ww=Math.max(.8,(en-st)/(t1-t0)*w);let col=seg.stage.includes('/p1/')?C.rust:seg.stage.includes('/p0/')?C.teal:(seg.kind==='compute'&&seg.resource==='client:0'?C.blue:C.teal);box(s,xx,yy+6,ww,rowH-17,col);}}
for(let t=t0;t<t1+1e-9;t+=(t1-t0)/4){let xx=x+(t-t0)/(t1-t0)*w;line(s,xx,y-5,xx,y+h,C.line,1);text(s,xx-17,y+h+4,90,25,t.toFixed(t1-t0<1?2:0)+'s',18,C.muted);}}
let hx=195+6.513961537/8*1015;box(s,hx,198,.3/8*1015,174,'#F0D8CC');timeline(195,201,1015,168,0,8);text(s,208,181,175,25,'Prefix FP',17,C.muted);text(s,445,181,290,25,'Suffix FP/BP',17,C.muted);text(s,820,181,270,25,'Prefix BP',17,C.muted);text(s,650,390,560,29,'6.514–6.814 s 切换期间：ED仍在计算',22,C.rust,true);text(s,60,412,550,35,'前向阶段放大：1.57–1.94 s',22,C.teal,true);text(s,640,425,580,28,'青：路径0；棕：路径1；蓝：ED计算',19,C.muted);timeline(195,459,1015,116,1.57,1.94);text(s,60,625,1160,28,'完成 7.839679 s；同 ES 路径计算串行，但计算可与另一条路径通信重叠。',23,C.teal,true);}
// 20
{let s=base('实验验证分割正确性、移动调度效果和求解成本','最终研究点实验报告；LeNet/AlexNet验收；protocol.json','数据分用户隔离，960/79train576/25val198/9new，CV590/113地区预选。48条件6068窗口条件非独立6068移动样本，77330策略记录。多终端2/4/8释放对齐构造并发。86工程回归和两模型CPU/GPU正确性。不要把数值正确性当收敛或实机性能证据。');heading(s,60,145,'① 分割与更新正确性');text(s,60,195,1160,90,'同初始化、同批次，对比未切分与显式消息切分：输出、loss、参数/输入梯度。\n两终端两步将路径数从(2,3)改为(5,1)，检查共享更新仍保持等价。',25);heading(s,60,321,'② 轨迹与公平对照');text(s,60,371,1160,93,'训练960窗/79用户，验证576窗/25用户，确认198窗/9位新用户。\n另有五折用户验证590窗/113用户；各策略共用候选、profile、资源与轨迹。',25);heading(s,60,495,'③ 参数与计时口径');text(s,60,545,1160,98,'ED 2.4、ES 60/90 MFLOP/s，骨干100 Mbps，主实验热缓存。\n公开GPS驱动仿真；48条件复用窗口，多终端是释放对齐的构造并发。',25);}
// 21 only numerical comparison table
{let s=base('结果：强静态已接近当前候选池的完成数上限','20261013T085427-c248215d/研究点实验报告、metrics、paired_effects','统一10ms开销下的完成数。risk与strongstatic两个新面板等于同池truefuture；CV多1但配对用户整簇bootstrap区间包含0。样本池内oracle为诊断，不能推断未来所有环境预测无益。主窗口中固定ES0弱不作为预测贡献证据。');text(s,60,141,1160,48,'统一 d=10 ms；风险策略即“移动情景驱动的分割调度”。',26);table(s,[['条件','强静态','移动情景调度','池内真实未来'],['新用户 batch4，B=2 s','188/198','188/198','188/198'],['新用户 batch16，B=8 s','193/198','193/198','193/198'],['用户CV batch16，B=8 s','565/590','566/590','566/590']],60,220,1160,260,[470,215,260,215],25);text(s,60,525,1160,110,'两个新用户条件的完成数已达到同池真实未来参考，配置改进余量很小。\n用户CV增加1/590，用户配对区间包含0；当前不支持稳定完成率优势。',26,C.teal,true);}
// 22
{let s=base('调度开销必须占用同一个服务窗口','native_metrics；native同语义核验；实验重放记录','Python1091.81/1511.46ms为中位，native12.80/16.14ms；统一10ms下相对static截尾平均改善6.3/23.7ms但不能均值减中位作为净增益。计入实际开销重放后的成功数186/198193/198。18204次相同选择说明实现加速，未新增决策方法。搜索后未重观测预测，尚非滚动控制。');eq(s,'charged',60,138,1160,77);heading(s,60,249,'batch4，预算2 s');text(s,60,301,1160,65,'Python 中位 1,091.81 ms     →     C++ 12.80 ms     →     完成 186/198',29,C.ink,true);heading(s,60,400,'batch16，预算8 s');text(s,60,452,1160,65,'Python 中位 1,511.46 ms     →     C++ 16.14 ms     →     完成 193/198',29,C.ink,true);text(s,60,563,1160,81,'18,204 次选择与 Python 一致，说明加速保持原决策语义。\n重放支付实测耗时并固定原选择；搜索结束后未再次观测与重规划。',25,C.teal,true);}
// 23
{let s=base('本次扩展已具体落到哪些建模与方法环节','初稿第4章；当前代码与冻结实验结果','结尾回到用户研究定位。实现已具备对移动影响下任务分割与并行调度的具体表达与可复核评价。净性能新意边界要实事求是；后续讨论可针对先验预定义的配置敏感移动资源条件，而非事后挑样。未增加新实验。');heading(s,60,147,'建模：把分割和分配映射成可执行的工作量与依赖');text(s,60,199,1160,84,'每条路径的感受野、FLOP、四类消息、参数共享与内存均可计算；\n轨迹进一步决定AP、传输速率、切换暂停和共同截止。',27);heading(s,60,329,'方法：在同一移动情景中比较完整的并行执行过程');text(s,60,381,1160,84,'候选生成 → 逐方案建图 → 共享资源回放 → 成功优先选择；\n输出明确的路径数与节点分配，并计入搜索耗时。',27);rule(s,60,495,1160);text(s,60,531,1160,109,'讨论重点：哪些预先定义的移动/资源条件会改变最优分割与分配？\n这些条件下，移动信息带来的配置收益能否覆盖求解成本？',28,C.teal,true);}
await (await PresentationFile.exportPptx(p)).save(ROOT+'/build/discussion-draft.pptx');
for(let i=0;i<p.slides.items.length;i++){const s=p.slides.items[i];const png=await p.export({slide:s,format:'png',scale:1.5});await fs.writeFile(ROOT+'/qa/slides/slide-'+String(i+1).padStart(2,'0')+'.png',new Uint8Array(await png.arrayBuffer()));const layout=await s.export({format:'layout'});await fs.writeFile(ROOT+'/qa/slides/slide-'+String(i+1).padStart(2,'0')+'.layout.json',await layout.text());}
console.log('Exported',p.slides.items.length,'slides');
