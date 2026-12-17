#!/bin/sh
### Submit one leave-one-cell-line-out training job per context.
###
###   sh scripts/sweep_folds.sh
###
### Seven folds, each holding out one line as the unseen context. This is the main
### experiment: the whole claim of the project is that the model generalises to a
### context it has never seen, and with only seven lines each fold matters.

set -eu

LINES="${LINES:-K562 HEK293T HCT116 Jurkat RPE1 H1 HepG2}"

for line in $LINES; do
    echo "submitting fold: held out = $line"
    bsub -J "geneflow2-$line" -env "all, HELD_OUT_LINE=$line" < scripts/train.sh
done
