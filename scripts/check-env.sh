#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
for tool in xelatex latexmk biber bibtex kpsewhich; do
  command -v "$tool"
done
xelatex --version | head -n 2
latexmk -v
biber --version
for package in ctexbook.cls fontspec.sty biblatex.sty gbt7714-numerical.bst gb7714-2015.bbx; do
  kpsewhich "$package"
done
