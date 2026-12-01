# 硕士论文项目约定

用户于2026-10-13要求建立独立硕士论文项目，后续以本项目写作。

1. 服务器/root/projects/master-thesis为论文唯一可编辑源。Mac入口/Users/eins/研三上/硕士毕业论文只用于连接、说明和生成PDF的只读预览。
2. 开始前读取README.md、plan/写作计划.md及plan/整体构思_2026-10-13.md。本项目独立于/root/projects/mfed实验工程；不因写作去修改或重跑实验。
3. LaTeX入口为latex/graduate.tex，按nwputhesis原目录组织。用户于2026-10-14明确要求六章正文统一放在latex/content/thesis/graduate/chapters.tex，不再拆为每章独立文件。信息、摘要、文献等使用同目录的info.tex、abstract.tex、reference.bib；图片放latex/content/figures。原模板与字体来源及哈希记录保留在template中。
4. 编译使用本项目scripts/build.sh及.tools内TeX Live，不修改系统Python和mfed环境，不设置全局TeX路径。默认禁止shell-escape，模板确需外部工具时单独检查其具体用途。
5. 正文修改后进行相应编译；只有实测成功才能标注可编译。build/logs/output均不作为研究实验数据。构建快照和失败日志保留。
6. 三项研究以材料索引和源报告为准。研究点2基准为2026-07-27 revise.pdf；研究点3必须读mfed服务器最新报告。当前没有概率方法稳定优于强静态的证据，不补造性能提升、引用或已完成实验。
7. 不整树复制实验工程、数据集、模型权重或虚拟环境。导入单份资料时记录源路径、版本与SHA-256；同名已有文件先比较。
8. 更新本项目plan/写作计划.md记录阶段工作、当前主张和未决项。整体构思是待讨论稿，章节和题目尚可调整。
9. SSH使用会话授权认证，密码/私钥/令牌不得写入项目文件或命令参数。
10. 当前是多文件LaTeX工程（六章正文合并在chapters.tex），编译在服务器执行；单文件编辑器不作为该项目已通过编译的证明。Mac scripts/build.sh命令保持不变，编译下载thesis.pdf。模板类、infra、字体原文件保持与固定上游提交一致；改动正文后核验产物。
