"""Library imports and version reporting for Lab 0."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn as sk


def library_versions() -> dict:
    """Return the installed versions of the core ML libraries."""
    return {
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "seaborn": sns.__version__,
        "sklearn": sk.__version__,
    }
