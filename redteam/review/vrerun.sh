#!/bin/bash
# Review rerun on one GPU, from a copy of the final code.
cd /home/user
# 1. the stored reference (training-free: scoring it reruns it) and the evaluator's controls
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# 2. with these localizers added to method/localizers/: redteam/v2/localizers/v_specific.py and, from redteam/review/,
#    v_specific_s7.py (new seeds 7100/7200), v_ref_seed7000.py and the probe vprobe_nonconcept.py
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vvariants_test.json
