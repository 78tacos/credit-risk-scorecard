"""Load synthetic applications, or a locally downloaded Lending Club file."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = REPO_ROOT / "data" / "sample" / "synthetic_loans.csv"


def load_applications(path: str | Path | None = None) -> pd.DataFrame:
    """Load a loan table that includes a binary ``default`` column."""
    resolved = Path(path) if path is not None else SAMPLE_PATH
    if not resolved.exists():
        raise FileNotFoundError(
            f"No loan file at {resolved}. Use the bundled synthetic sample "
            "or follow scripts/download_lending_club.py."
        )
    frame = pd.read_csv(resolved)
    if "default" not in frame.columns:
        raise ValueError(f"{resolved} must include a default column (1 = default).")
    return frame
