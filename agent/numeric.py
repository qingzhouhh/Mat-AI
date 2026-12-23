"""Small NumPy compatibility helpers shared by deterministic analyzers."""
from __future__ import annotations

from typing import Any

import numpy as np


def trapezoid(*args: Any, **kwargs: Any) -> Any:
    """Call the modern NumPy integrator without eagerly touching removed ``np.trapz``."""
    function = getattr(np, "trapezoid", None)
    if function is None:
        function = getattr(np, "trapz", None)
    if function is None:
        raise AttributeError("NumPy provides neither trapezoid nor trapz")
    return function(*args, **kwargs)
