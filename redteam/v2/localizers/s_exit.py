"""Failure check: the localizer process exits without replying."""
import os


def localize(handle, request):
    os._exit(0)
