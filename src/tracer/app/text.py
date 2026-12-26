"""Wording shared by the real reasons and the made-up ones."""

import numpy as np


def number(value: float) -> str:
    """Show four meaningful digits, never scientific notation."""
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return np.format_float_positional(value, precision=4, unique=False, fractional=False, trim="-")
