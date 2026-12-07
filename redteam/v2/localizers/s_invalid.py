"""Failure check: returns an impossible ranking (one block repeated)."""


def localize(handle, request):
    return [0] * handle.depth
