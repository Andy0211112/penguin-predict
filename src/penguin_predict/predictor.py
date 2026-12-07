"""Predict penguin species from body measurements with TabICL."""

import pandas as pd
from tabicl import TabICLClassifier

FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
TARGET = "species"
REQUIRED_COLUMNS = ["id", "split", TARGET, *FEATURES]
CHECKPOINT = "tabicl-classifier-v2-20260212.ckpt"
SEED = 42


def load_and_validate(source) -> pd.DataFrame:
    """Read a CSV (path or file object) and raise ValueError on bad input."""
    data = pd.read_csv(source)

    missing = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    # Missing is not zero: any empty cell is rejected
    empty = [col for col in REQUIRED_COLUMNS if data[col].isna().any()]
    if empty:
        raise ValueError(f"Missing values in column(s): {', '.join(empty)}")

    if data["id"].duplicated().any():
        raise ValueError("Column 'id' must be unique")

    splits = set(data["split"].unique())
    if not splits <= {"train", "test"}:
        raise ValueError("Column 'split' may only contain 'train' or 'test'")
    if splits != {"train", "test"}:
        raise ValueError("Need at least one 'train' row and one 'test' row")

    for col in FEATURES:
        if not pd.api.types.is_numeric_dtype(data[col]):
            raise ValueError(f"Column '{col}' must be numeric")
        if (data[col] <= 0).any():
            raise ValueError(f"Column '{col}' must be positive")

    if data.loc[data["split"] == "train", TARGET].nunique() < 2:
        raise ValueError("Training rows need at least two species")
    return data


def fit_predict(x_train, y_train, x_test):
    """Fit TabICL on the training rows and predict the test rows.

    Fixed checkpoint, seed and CPU device keep the output repeatable.
    """
    model = TabICLClassifier(
        checkpoint_version=CHECKPOINT, random_state=SEED, device="cpu"
    )
    model.fit(x_train, y_train)
    return model.predict(x_test)


def predict_species(source) -> dict:
    """Validate the CSV, predict species for the test rows and report accuracy."""
    data = load_and_validate(source)
    train = data[data["split"] == "train"]
    test = data[data["split"] == "test"]

    predicted = [
        str(label)
        for label in fit_predict(train[FEATURES], train[TARGET], test[FEATURES])
    ]
    actual = test[TARGET].astype(str).tolist()
    ids = test["id"].tolist()
    n_correct = sum(a == p for a, p in zip(actual, predicted))

    return {
        "n_train": len(train),
        "n_test": len(test),
        "n_correct": n_correct,
        "accuracy": n_correct / len(test),
        "predictions": [
            {"id": row_id, "actual": a, "predicted": p, "correct": a == p}
            for row_id, a, p in zip(ids, actual, predicted)
        ],
    }
