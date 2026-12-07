#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: 0 GB
#
# This environment fetches nothing from external sources.  Its data are
# procedural (data/synthetic_lock.py), and its frozen generators are small
# files committed to git (data/generators/*.pt, eval/test/assets/*.pt) that
# are built from fixed seeds by data/train_generator.py and
# eval/test/build_hidden.py.  Idempotent: this script only creates the
# gitignored download folder and checks the committed generators.
set -e
cd /home/user
mkdir -p data/downloads
missing=0
for f in data/generators/p1.pt data/generators/p2.pt data/generators/p3.pt \
         eval/test/assets/h1.pt eval/test/assets/h2.pt eval/test/assets/h3.pt; do
  if [ ! -f "$f" ]; then echo "missing $f (rebuild with scripts/reproduce.sh on a GPU node)"; missing=1; fi
done
[ $missing -eq 0 ] && echo "nothing to download; generator files present in the repository"
exit 0
