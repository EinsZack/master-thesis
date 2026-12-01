#!/usr/bin/env bash
# 请source本文件；不修改系统PATH配置。
thesis_root="$(cd -- "$(dirname -- "$BASH_SOURCE")/.." && pwd)"
export THESIS_ROOT="$thesis_root"
export PATH="$thesis_root/.tools/texlive/2026/bin/x86_64-linux:$PATH"
export TEXMFHOME="$thesis_root/.tools/texmf-home"
export TEXMFVAR="$thesis_root/.cache/texmf-var"
export TEXMFCONFIG="$thesis_root/.cache/texmf-config"
