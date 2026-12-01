#!/bin/bash
cd /root/projects/mfed/v2
PY=/root/projects/mfed/code/.venv/bin/python
M='[["fedflas_once","stationary","inf"],["reactive_step","stationary",0],["reactive_gain","stationary",0,{"gain":true,"T":5}],["mfed","knn",0,{"gain":true,"T":10}],["oracle_gain","oracle",0,{"gain":true,"T":10}]]'
run(){ $PY scripts/run_group_exp.py "$1" "$2" > logs/$1.log 2>&1; }
run sens_reconf0.1 '{"per_mode":25,"procs":150,"reconf":0.1,"methods":'"$M"'}'
run sens_reconf1.0 '{"per_mode":25,"procs":150,"reconf":1.0,"methods":'"$M"'}'
run sens_reconf2.0 '{"per_mode":25,"procs":150,"reconf":2.0,"methods":'"$M"'}'
run sens_bh50 '{"per_mode":25,"procs":150,"reconf":0.5,"deployment":{"bh_bw":5.96},"methods":'"$M"'}'
run sens_bh1000 '{"per_mode":25,"procs":150,"reconf":0.5,"deployment":{"bh_bw":119.2},"methods":'"$M"'}'
run sens_c3 '{"per_mode":25,"procs":150,"reconf":0.5,"clients":3,"methods":'"$M"'}'
run sens_c10 '{"per_mode":25,"procs":150,"reconf":0.5,"clients":10,"methods":'"$M"'}'
run sens_site800 '{"per_mode":25,"procs":150,"reconf":0.5,"deployment":{"site":800.0},"methods":'"$M"'}'
run sens_site2000 '{"per_mode":25,"procs":150,"reconf":0.5,"deployment":{"site":2000.0},"methods":'"$M"'}'
run sens_reconf0.5 '{"per_mode":25,"procs":150,"reconf":0.5,"methods":'"$M"'}'
echo ALLDONE > logs/sens_done.flag
