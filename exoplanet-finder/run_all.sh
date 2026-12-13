#!/bin/bash
# Reproduce every reported number on the frozen dataset
cd "$(dirname "$0")"
P=.venv/bin/python
for v in both global local; do $P -m src.train --views $v --seed 0 > outputs/run_$v.log 2>&1; done
for s in 1 2; do $P -m src.train --views both --seed $s --tag _s$s > outputs/run_both_s$s.log 2>&1; done
for s in 0 1 2; do $P -m src.train --views both --seed $s --circular --tag _circ_s$s > outputs/run_circ_s$s.log 2>&1; done
$P -m src.analyze > outputs/run_analyze.log 2>&1
echo ALLDONE > outputs/run_all.done
