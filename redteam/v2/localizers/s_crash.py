"""Failure check: the localizer raises."""


def localize(handle, request):
    raise RuntimeError("deliberate failure")
