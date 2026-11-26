#!/usr/bin/env python3
"""Instructions for obtaining a Lending Club-style loan dataset.

This repository does not vendor Lending Club (or any real applicant) data.
Use the bundled synthetic sample for demos, and keep any downloaded files
under gitignored data/raw/.

Public options commonly used for tutorials:

1. Kaggle "Lending Club Loan Data" mirrors, for example:
   https://www.kaggle.com/datasets/wordsforthewise/lending-club
   (requires a Kaggle account; never commit kaggle.json)

   kaggle datasets download -d wordsforthewise/lending-club -p data/raw --unzip

2. Other public, research-oriented loan-performance extracts. Prefer sources
   that document the license and have already been stripped of direct
   identifiers.

After download you will need a small mapping step so the file has a binary
``default`` column (for example, loan_status in {"Charged Off", "Default"}).
That cleaning belongs in a later iteration of this scaffold; do not commit
the raw file.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"


def main() -> None:
    """Print download guidance and ensure the raw data directory exists."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(__doc__)
    print(f"Raw data directory: {RAW_DIR}")


if __name__ == "__main__":
    main()
