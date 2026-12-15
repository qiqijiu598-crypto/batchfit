"""batchfit — Vectorized batched Levenberg-Marquardt solver + interactive cftool UI."""

from batchfit.api import BatchFitResult, ComparisonResult, compare, fit
from batchfit.backends import NumPyBackend, TorchBackend, get_backend
from batchfit.codegen import generate_code
from batchfit.models import (
    CustomModel,
    DampedSine,
    DoubleExponential,
    Exponential,
    Gaussian,
    Linear,
    Logistic,
    Lorentzian,
    MichaelisMenten,
    Model,
    MultiPeak,
    Polynomial,
    Power,
    PseudoVoigt,
    Sine,
    get_model,
    list_models,
)
from batchfit.solver import LMSolverResult, batched_lm
from batchfit.surface import (
    CustomSurfaceModel,
    Gaussian2D,
    Plane2D,
    Poly2D,
    SurfaceFitResult,
    SurfaceModel,
    fit_surface,
    get_surface_model,
    list_surface_models,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "fit",
    "compare",
    "fit_surface",
    "batched_lm",
    "BatchFitResult",
    "ComparisonResult",
    "SurfaceFitResult",
    "LMSolverResult",
    "Model",
    "CustomModel",
    "Linear",
    "Polynomial",
    "Exponential",
    "DoubleExponential",
    "Power",
    "Gaussian",
    "Lorentzian",
    "PseudoVoigt",
    "MultiPeak",
    "Logistic",
    "Sine",
    "DampedSine",
    "MichaelisMenten",
    "SurfaceModel",
    "Plane2D",
    "Poly2D",
    "Gaussian2D",
    "CustomSurfaceModel",
    "get_model",
    "list_models",
    "get_surface_model",
    "list_surface_models",
    "generate_code",
    "get_backend",
    "NumPyBackend",
    "TorchBackend",
]
