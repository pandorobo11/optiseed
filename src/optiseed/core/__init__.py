"""Core data types and validation: spaces, configs, designs and seeds.

This layer imports nothing else from :mod:`optiseed`. The public facade is optiseed.api.
"""

from optiseed.core.space import Boolean, Categorical, Continuous, Discrete, Integer

__all__ = ["Boolean", "Categorical", "Continuous", "Discrete", "Integer"]
