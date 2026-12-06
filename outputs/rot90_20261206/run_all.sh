#!/bin/bash
# rot90 study driver (2026-12-06): prep the three data sets in parallel, train 6 variants on the one GPU, then evaluate.
# beta5 (unrotated control) dropped: only 27/467 July CPIs complete on 2026-12-06.
cd /rds/projects/g/gashinms-1005113/Yao/programs/ISAR-3DGS || exit 1
PY=/rds/homes/g/gey/miniconda3/bin/python; L=outputs/rot90_20261206
echo "$(date +%T) prep start"
for k in rx90 ry90; do $PY -u $L/rot90.py prep $k > $L/prep_$k.log 2>&1 & done; wait
grep -h "PREP_DONE\|INIT_VS_GT\|Error" $L/prep_*.log
for k in rx90 ry90; do [ -f $L/$k/jul17_24_skynet5d_d1to8/run/config.json ] || { echo "prep failed $k"; exit 1; }; done
echo "$(date +%T) train start"
for k in rx90 ry90; do for v in s256n15 base; do $PY -u $L/rot90.py run $k $v > $L/run_${k}_$v.log 2>&1 & sleep 30; done; done; wait
echo "$(date +%T) eval"; $PY -u $L/rot90.py eval > $L/eval.log 2>&1; echo "$(date +%T) ALL_DONE"
