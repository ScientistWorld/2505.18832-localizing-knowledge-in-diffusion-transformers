"""Hand-written rule: first blocks first (no generation)."""


def localize(handle, request):
    return list(range(handle.depth))
