#!/bin/bash
set -u
FX1=${FX1_ROOT:-/root/autodl-tmp/PGE-ProtoNet/FX1}
PY=/root/miniconda3/bin/python
cd $FX1/groupsplicenet
$PY -u $FX1/scripts/reeval_bc8.py > $FX1/logs/transfer_bc8.log 2>&1
echo "bc8 exit=$?" >> $FX1/logs/transfer_chain.log
$PY -u $FX1/scripts/reeval_bc8_efc.py > $FX1/logs/transfer_bc8_efc.log 2>&1
echo "bc8_efc exit=$?" >> $FX1/logs/transfer_chain.log
