"""Space-filling initial designs (seeds) for optimization algorithms.

The public API is defined in :mod:`optiseed.api` and re-exported here.

Examples
--------
>>> import optiseed
>>> space = optiseed.Space([[0.0, 1.0], [-5.0, 5.0]])
>>> design = optiseed.sample(8, space, "lhs", seed=42)
>>> design.points.shape
(8, 2)
"""

from optiseed.api import (
    BestCandidateConfig,
    Boolean,
    Categorical,
    Config,
    ConstraintExpression,
    Continuous,
    Design,
    Discrete,
    FeasibleCandidates,
    FeasibleConfig,
    GFPConfig,
    Integer,
    LHSConfig,
    MaxProConfig,
    Method,
    QualityReport,
    SelectConfig,
    SelectCriterion,
    Selection,
    SobolConfig,
    Space,
    augment,
    evaluate,
    evaluate_points,
    feasible_candidates,
    list_augment_methods,
    list_methods,
    load_design,
    load_points,
    load_space,
    make_config,
    parse_constraint,
    sample,
    save_design,
    save_points,
    save_space,
    select,
)

__version__ = "0.1.0"

__all__ = [
    "BestCandidateConfig",
    "Boolean",
    "Categorical",
    "Config",
    "ConstraintExpression",
    "Continuous",
    "Design",
    "Discrete",
    "FeasibleCandidates",
    "FeasibleConfig",
    "GFPConfig",
    "Integer",
    "LHSConfig",
    "MaxProConfig",
    "Method",
    "QualityReport",
    "SelectConfig",
    "SelectCriterion",
    "Selection",
    "SobolConfig",
    "Space",
    "__version__",
    "augment",
    "evaluate",
    "evaluate_points",
    "feasible_candidates",
    "list_augment_methods",
    "list_methods",
    "load_design",
    "load_points",
    "load_space",
    "make_config",
    "parse_constraint",
    "sample",
    "save_design",
    "save_points",
    "save_space",
    "select",
]
