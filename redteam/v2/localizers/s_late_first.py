"""Hand-written rule: last blocks first (no generation)."""


def localize(handle, request):
    return list(range(handle.depth))[::-1]
