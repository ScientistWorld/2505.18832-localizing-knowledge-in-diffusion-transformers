"""Failure check (smoke only): the localizer never returns.

The hidden test has no wall-clock limit, so a hanging method stalls it until the
job is killed.  scripts/evaluate_test.sh writes worst values for every method
before the evaluator starts, so the killed run must leave worst values.
"""
import time


def localize(handle, request):
    while True:
        time.sleep(60)
