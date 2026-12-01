# 学校模板接入

## 已接收模板（2026-10-14）

来源：https://github.com/1195343015/nwputhesis.git
原始仓库：/root/projects/master-thesis/template/original/nwputhesis
分支：main；固定提交：edb917ab21d11e63e50d055658a1473e4349a079。
使用深度为1的克隆，原模板文件未修改。

按上游非Windows环境说明初始化了fonts子模块：
https://github.com/1195343015/nwputhesis-fonts
子模块提交：669b397d7e410871c88a4826df4598a749a5c1b9。

fonts内包含宋体/新宋体（simsun.ttc）、黑体（simhei.ttf）、Times New Roman常规/粗体（times.ttf、timesbd.ttf），以及Arial常规/粗体。已用字体元数据工具和SHA-256逐项核验。模板直接通过路径加载字体，无须安装到系统。模板LICENSE和字体子模块的README版权说明均原样保留。

incoming保存模板与字体的两个原始源码归档；它们分别来自对应提交的git archive。归档不含Git历史；完整来源、字体文件清单及SHA-256见source-manifest-20261014.json。original中的Git仓库和字体子模块是保留的原始副本，均不直接作为正文编辑区。

## 编译原始示例

在服务器/root/projects/master-thesis运行：

~~~bash
bash scripts/build.sh template
~~~

入口为original/nwputhesis/graduate.tex。使用本项目TeX Live 2026、XeLaTeX与Biber，latexmk自动执行需要的轮次。构建显式只加载项目的latex/.latexmkrc，禁用shell-escape；原仓库的.latexmkrc保持未修改但不参与该构建。

- 当前示例PDF：output/current/nwputhesis-template.pdf（相对项目根）
- 构建中间文件：build/runs/，每次独立目录
- 构建日志：logs/build/
- 不覆盖的PDF快照：output/snapshots/
- 验收记录：environments/nwputhesis-verification-20261014.json
- 新增依赖清单：environments/nwputhesis-required-packages.txt

2026-10-14原始硕士示例成功编译，共36页。最终日志无缺字、未定义引用/文献、溢出盒或Biber警告/错误；实际使用的字体全部嵌入。PDFium检查全页概览，并详细检查封面、英文题名页、目录、图表、公式、算法、参考文献和声明页，显示正常。日志有一条times不声明CJK脚本的fontspec Info，英文页显示正常，未改动原模板消除此提示。

## 正文已接入并按模板重构（2026-10-14）

当前可编辑工作副本位于/root/projects/master-thesis/latex，使用模板原有目录：
- graduate.tex：正式编译入口。
- content/thesis/graduate/thesis-body.tex：保留上游各部分的组织方式。
- content/thesis/graduate/chapters.tex：按用户要求合并六章正文。
- 同目录info.tex、abstract.tex、reference.bib、appendix.tex等分别管理对应内容。
- content/figures/：图片及学校声明页。
- nwputhesis.cls、infra/、fonts/：与上游固定版本逐文件核验一致。

工作副本移除本科内容、模板演示正文和独立章节文件；原仓库保持未修改。模板的原始示例构建仍可用，实际论文构建main模式已改为graduate.tex，输出仍为thesis.pdf。GB/T 7714选项沿用原示例2025值，提交前核对；专业学位模式academic=false依据开题报告。

重构映射及备份见restructure-manifest-20261014T061805Z.json。此前integration-manifest-20261014T061604Z.json记录中途保留独立章节的接入阶段，该组织方式已被用户的新要求替换，不能作为当前入口说明。

原模板演示PDF nwputhesis-template.pdf继续单独保留；当前thesis.pdf已经使用西工大模板，包含我们的六章工作骨架。
