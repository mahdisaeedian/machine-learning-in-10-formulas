"""Settings shared by the demos, the animations and the command line."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEED = 42
DEFAULT_ASSETS_DIR = Path("assets")
DEFAULT_DPI = 300

Metrics = dict[str, float]


@dataclass(frozen=True)
class RunConfig:
    """Where and how figures are written."""

    output_dir: Path = DEFAULT_ASSETS_DIR
    dpi: int = DEFAULT_DPI


def set_seed() -> None:
    """Reset NumPy's global generator so every demo is reproducible alone."""
    np.random.seed(SEED)
