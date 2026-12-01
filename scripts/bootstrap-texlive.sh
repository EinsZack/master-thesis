#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
cd "$THESIS_ROOT"
if [[ -x ".tools/texlive/2026/bin/x86_64-linux/tlmgr" ]]; then
  echo "Existing project TeX Live found; checking environment without upgrading."
  exec bash scripts/check-env.sh
fi
mkdir -p build/downloads logs/install
if [[ ! -s build/downloads/install-tl-unx.tar.gz ]]; then
  curl --fail --location --retry 2 --output build/downloads/install-tl-unx.tar.gz https://mirrors.tuna.tsinghua.edu.cn/CTAN/systems/texlive/tlnet/install-tl-unx.tar.gz
fi
sha256sum -c environments/installer.sha256
tar -xzf build/downloads/install-tl-unx.tar.gz -C build/downloads
installer="$(find build/downloads -maxdepth 2 -name install-tl -type f | sort | tail -n 1)"
if [[ -z "$installer" ]]; then echo "TeX Live installer missing." >&2; exit 1; fi
log_stamp="$(date -u +%Y%m%dT%H%M%SZ)-$$"
perl "$installer" --profile environments/texlive.profile --repository https://mirrors.tuna.tsinghua.edu.cn/CTAN/systems/texlive/tlnet 2>&1 | tee "logs/install/reinstall-$log_stamp.log"
xargs tlmgr install < environments/required-packages.txt 2>&1 | tee "logs/install/packages-$log_stamp.log"
bash scripts/check-env.sh
