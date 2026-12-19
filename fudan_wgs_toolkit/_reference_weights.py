"""Complementary PHRED weights in double precision."""

import math
import numpy as np


def reference_complementary_phred(values):
    """Return R's -10*log10(1-10^(-raw_phred/10)) in the original order.

    This function is used only when deriving a complementary annotation from raw
    PHRED.  It must not replace a complementary column supplied by the caller.
    Returns a NumPy array. Zero maps to positive infinity, as in R.
    """
    raw = np.asarray(values, dtype=np.float64)
    result = np.empty(raw.shape, dtype=np.float64)
    for index, value in enumerate(raw.flat):
        value = float(value)
        if math.isnan(value):
            result.flat[index] = value + 0.0
            continue
        try:
            power = math.pow(10.0, -value / 10.0)
        except OverflowError:
            result.flat[index] = math.nan
            continue
        complement = 1.0 - power
        result.flat[index] = (
            math.inf
            if complement == 0.0
            else math.nan if complement < 0.0 else -10.0 * math.log10(complement)
        )
    return result
