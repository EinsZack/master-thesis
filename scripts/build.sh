#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
mode=main
if [[ $# -gt 0 ]]; then mode="$1"; fi
case "$mode" in
  main) source_dir="$THESIS_ROOT/latex"; entry=graduate.tex; stem=graduate; result=thesis ;;
  template) source_dir="$THESIS_ROOT/template/original/nwputhesis"; entry=graduate.tex; stem=graduate; result=nwputhesis-template ;;
  smoke) source_dir="$THESIS_ROOT/checks"; entry=environment-smoke.tex; stem=environment-smoke; result=environment-smoke ;;
  *) echo "Usage: bash scripts/build.sh [main|smoke|template]" >&2; exit 2 ;;
esac
command -v xelatex >/dev/null
command -v latexmk >/dev/null
run_id="$(date -u +%Y%m%dT%H%M%SZ)-$$"
run_dir="$THESIS_ROOT/build/runs/$run_id-$mode"
log_dir="$THESIS_ROOT/logs/build/$run_id-$mode"
snapshot="$THESIS_ROOT/output/snapshots/$run_id-$mode"
mkdir -p "$run_dir" "$log_dir" "$THESIS_ROOT/output/current"
mkdir "$snapshot"
cd "$source_dir"
latexmk -norc -r "$THESIS_ROOT/latex/.latexmkrc" -xelatex -outdir="$run_dir" "$entry" 2>&1 | tee "$log_dir/build.log"
test -s "$run_dir/$stem.pdf"
cp "$run_dir/$stem.pdf" "$snapshot/$result.pdf"
cp "$run_dir/$stem.pdf" "$THESIS_ROOT/output/current/.$result.pdf.tmp"
mv "$THESIS_ROOT/output/current/.$result.pdf.tmp" "$THESIS_ROOT/output/current/$result.pdf"
sha256sum "$snapshot/$result.pdf" > "$snapshot/SHA256SUMS"
printf '%s\n' "$THESIS_ROOT/output/current/$result.pdf"
