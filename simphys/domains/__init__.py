"""Domain feature plugins for SimPhys."""

from .amorphous import (
    AMORPHOUS_FEATURE_NAMES,
    AmorphousFeaturizer,
    compute_amorphous_descriptors,
)
from .metallurgy import (
    CORE_PHYSICS_NAMES,
    METALLURGY_FEATURE_NAMES,
    MetallurgyFeaturizer,
    compute_core_physics,
    compute_metallurgy_descriptors,
)

__all__ = [
    "AMORPHOUS_FEATURE_NAMES",
    "AmorphousFeaturizer",
    "CORE_PHYSICS_NAMES",
    "METALLURGY_FEATURE_NAMES",
    "MetallurgyFeaturizer",
    "compute_amorphous_descriptors",
    "compute_core_physics",
    "compute_metallurgy_descriptors",
]
