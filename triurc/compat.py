"""Strict iteration on Python 3.9 and later."""
from itertools import zip_longest


def strict_zip(*iterables):
    """Preserve zip(strict=True) length checks even on Python 3.9."""
    missing = object()
    for row in zip_longest(*iterables, fillvalue=missing):
        if any(value is missing for value in row):
            raise ValueError("Expected iterables of equal length")
        yield row
