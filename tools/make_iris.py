"""Build data/iris_split.csv from scikit-learn's bundled Iris data (CC BY 4.0).

Run from the repo root: python tools/make_iris.py
"""

from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Write the Iris data in the project's CSV format (target column 'species')."""
    iris = load_iris(as_frame=True)
    data = iris.data.rename(columns=lambda name: name.replace(" (cm)", "_cm"))
    data.columns = [name.replace(" ", "_") for name in data.columns]
    data.insert(0, "species", [iris.target_names[t] for t in iris.target])
    data.insert(0, "id", range(1, len(data) + 1))

    train_idx, _ = train_test_split(
        data.index, test_size=0.3, stratify=data["species"], random_state=42
    )
    data.insert(1, "split", "test")
    data.loc[train_idx, "split"] = "train"
    data.to_csv(ROOT / "data" / "iris_split.csv", index=False)


if __name__ == "__main__":
    main()
