# 西工大硕士论文写作目录

本目录以用户提供的nwputhesis仓库为工作副本；原模板及来源记录保存在项目template目录。

- graduate.tex：总入口与专业/学术学位、盲审、参考文献规范等选项。
- content/thesis/graduate/chapters.tex：六章正文统一写作文件。
- content/thesis/graduate/info.tex：题目、作者、导师、专业和日期。
- content/thesis/graduate/abstract.tex：中文与英文摘要。
- content/thesis/graduate/reference.bib：正文参考文献。
- content/thesis/graduate/committee.tex：评阅与答辩委员会。
- content/thesis/graduate/appendix.tex：附录。
- content/thesis/graduate/acknowledgements.tex：致谢。
- content/thesis/graduate/accomplishments.tex：科研成果页。
- content/thesis/graduate/accomplishments.bib：可选的本人学术成果文献库，目前为空。
- content/thesis/graduate/thesis-body.tex：按模板顺序组织各部分，通常不需要修改。
- content/figures/：图片；学校授权声明PDF也保存在此处。
- nwputhesis.cls、infra/、fonts/：模板文档类、排版资源与字体。

在服务器/root/projects/master-thesis运行bash scripts/build.sh main。
输出为/root/projects/master-thesis/output/current/thesis.pdf。

从Mac运行原命令即可编译并下载：
bash "/Users/eins/研三上/硕士毕业论文/scripts/build.sh"

当前正文是待扩写的六章骨架。姓名、学号、学院、专业、校内导师来自开题报告封面；英文姓名、导师职称、分类号、密级、申请日期等需核对填写。参考文献库为空，不包含演示条目。

上游完整说明位于/root/projects/master-thesis/template/original/nwputhesis/README.md。
