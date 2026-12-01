# 硕士毕业论文

服务器权威项目：/root/projects/master-thesis
Mac入口：/Users/eins/研三上/硕士毕业论文
连接：ssh -p 22031 root@10.13.0.9

本项目采用用户提供的西工大nwputhesis模板。2026-10-14按用户要求重构为模板原有目录，并将六章正文合并为一个chapters.tex。论文源文件与编译均在服务器；Mac只保存连接说明、脚本和只读PDF预览。

## 日常写作

| 内容 | 服务器文件 |
|---|---|
| 六章正文 | /root/projects/master-thesis/latex/content/thesis/graduate/chapters.tex |
| 题目、姓名、导师及日期 | /root/projects/master-thesis/latex/content/thesis/graduate/info.tex |
| 中英文摘要 | /root/projects/master-thesis/latex/content/thesis/graduate/abstract.tex |
| 参考文献 | /root/projects/master-thesis/latex/content/thesis/graduate/reference.bib |
| 附录 | /root/projects/master-thesis/latex/content/thesis/graduate/appendix.tex |
| 致谢 | /root/projects/master-thesis/latex/content/thesis/graduate/acknowledgements.tex |
| 评阅及答辩信息 | /root/projects/master-thesis/latex/content/thesis/graduate/committee.tex |
| 科研成果 | /root/projects/master-thesis/latex/content/thesis/graduate/accomplishments.tex |
| 图片 | /root/projects/master-thesis/latex/content/figures/ |

正文保留六章及原有标签，章节次序暂为研究点1、研究点3、研究点2。latex/graduate.tex是编译总入口；content/thesis/graduate/thesis-body.tex按上游模板顺序引入各部分。通常只需要修改chapters.tex、info.tex、abstract.tex和reference.bib。

文档类nwputhesis.cls、infra/和fonts/是经哈希核验的模板运行文件；上游原仓库保存在template/original/nwputhesis，不直接编辑原仓库写论文。旧main.tex、独立章节目录和config目录已从当前写作区撤下，完整保存在output/snapshots的迁移前备份中。

## 编译与预览

在Mac上继续运行原命令：

~~~bash
bash "/Users/eins/研三上/硕士毕业论文/scripts/build.sh"
~~~

该命令连接服务器，编译latex/graduate.tex，下载成功结果并核验SHA-256：
- 服务器最新论文：/root/projects/master-thesis/output/current/thesis.pdf
- Mac只读预览：/Users/eins/研三上/硕士毕业论文/preview/thesis.pdf
- 编译快照：/root/projects/master-thesis/output/snapshots/
- 日志：/root/projects/master-thesis/logs/build/
- 中间文件：/root/projects/master-thesis/build/runs/

编译失败时保留上一次成功PDF。服务器手动入口仍为bash scripts/build.sh main（在项目根目录执行），main是构建模式名称，不再表示main.tex文件。原模板示例可用bash scripts/build.sh template单独验证；输出nwputhesis-template.pdf，不覆盖正式工作稿。

## 其他目录

- template/：原模板、字体原始归档、版本哈希及重构映射。
- materials/：研究论文、历史报告与证据快照。
- plan/：整体构思、写作计划及手动写作指南。
- environments/：编译环境配置、包清单及验收记录。
- scripts/：环境与编译入口。
- checks/：编译链检查资料。
- .tools/、.cache/：项目隔离TeX Live与缓存。

## 当前状态

专业学位硕士模式（academic=false），使用随模板提供的宋体、黑体和Times字体。中文姓名、学号、学院、专业、校内导师依据开题报告；其他未确认信息保留待填写。英文题目是暂定译名。GB/T 7714版本暂沿用上游示例的2025选项，提交前核对学校当年要求。

2026-10-14已完成首轮完整初稿：六章正文约4万个中文字符，中英文摘要、总结展望和附录齐备；18图、15张正文表、5算法。文献库51条题录已核验，正文引用46条。知网6项仅公开题录和截断摘要，未获取全文。稿件供讨论与精修，尚未确认的个人信息、致谢和发表成果未编造。阅读说明见plan/首轮完整初稿说明_2026-10-14.md，待补项见plan/初稿待补信息_2026-10-14.md。

开始任务先读AGENTS.md、plan/写作计划.md及plan/整体构思_2026-10-13.md；写作不修改或重跑/root/projects/mfed实验工程。
