#!/bin/bash
# Reproduce the reference end to end.
#   1. (only if missing) build the frozen generators: public ones in data/generators,
#      hidden ones in eval/test/assets.  They are committed; rebuilding retrains them
#      from their fixed seeds (GPU, ~10 min each) and will not be bit-identical.
#   2. score every localizer on the train and test slices.
set -e
cd /home/user
for g in p1 p2 p3; do
  [ -f data/generators/$g.pt ] || python -m data.train_generator --name $g
done
python -m eval.test.build_hidden
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
