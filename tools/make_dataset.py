"""Build the project CSVs from the raw Palmer Penguins data (CC0).

Run from the repo root: python tools/make_dataset.py
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
KEEP = ["species", *FEATURES]


def main():
    """Write the full dataset, a small test sample and an invalid demo file."""
    raw = pd.read_csv(ROOT / "data" / "penguins.csv")
    clean = raw.dropna(subset=KEEP)[KEEP].reset_index(drop=True)
    clean.insert(0, "id", range(1, len(clean) + 1))

    # Stratified 70/30 split with a fixed seed, so every run gives the same split
    train_idx, _ = train_test_split(
        clean.index, test_size=0.3, stratify=clean["species"], random_state=42
    )
    clean.insert(1, "split", "test")
    clean.loc[train_idx, "split"] = "train"
    clean.to_csv(ROOT / "data" / "penguins_split.csv", index=False)

    # Small sample for tests: 10 train + 3 test rows per species
    small = pd.concat(
        [
            clean[clean["split"] == "train"].groupby("species").head(10),
            clean[clean["split"] == "test"].groupby("species").head(3),
        ]
    ).sort_values("id")
    small.to_csv(ROOT / "tests" / "data" / "penguins_small.csv", index=False)

    # Invalid file for the demo: the target column has the wrong name
    bad = clean.rename(columns={"species": "label"})
    bad.to_csv(ROOT / "data" / "penguins_bad.csv", index=False)


if __name__ == "__main__":
    main()
