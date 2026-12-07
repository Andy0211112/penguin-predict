"""Predict a class label for the test rows of a numeric CSV with TabICL.

The target column defaults to 'species', so penguin files work as before.
Every column except id, split and the target is used as a feature.
"""

import pandas as pd
from tabicl import TabICLClassifier

ID_COLUMN = "id"
SPLIT_COLUMN = "split"
DEFAULT_TARGET = "species"
CHECKPOINT = "tabicl-classifier-v2-20260212.ckpt"
SEED = 42


def load_and_validate(source, target=DEFAULT_TARGET):
    """Read a CSV (path or file object), check it, and return (data, features).

    Raises ValueError with a clear message on bad input.
    """
    data = pd.read_csv(source)

    required = [ID_COLUMN, SPLIT_COLUMN, target]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    features = [col for col in data.columns if col not in required]
    if not features:
        raise ValueError(
            "Need at least one feature column besides id, split and target"
        )

    # Missing is not zero: any empty cell is rejected
    empty = [col for col in data.columns if data[col].isna().any()]
    if empty:
        raise ValueError(f"Missing values in column(s): {', '.join(empty)}")

    if data[ID_COLUMN].duplicated().any():
        raise ValueError("Column 'id' must be unique")

    splits = set(data[SPLIT_COLUMN].unique())
    if not splits <= {"train", "test"}:
        raise ValueError("Column 'split' may only contain 'train' or 'test'")
    if splits != {"train", "test"}:
        raise ValueError("Need at least one 'train' row and one 'test' row")

    for col in features:
        if not pd.api.types.is_numeric_dtype(data[col]):
            raise ValueError(f"Feature column '{col}' must be numeric")

    if data.loc[data[SPLIT_COLUMN] == "train", target].nunique() < 2:
        raise ValueError("Training rows need at least two classes")
    return data, features


def fit_predict(x_train, y_train, x_test):
    """Fit TabICL on the training rows and predict the test rows.

    Fixed checkpoint, seed and CPU device keep the output repeatable.
    """
    model = TabICLClassifier(
        checkpoint_version=CHECKPOINT, random_state=SEED, device="cpu"
    )
    model.fit(x_train, y_train)
    return model.predict(x_test)


def predict_labels(source, target=DEFAULT_TARGET) -> dict:
    """Validate the CSV, predict the target for the test rows, report accuracy."""
    data, features = load_and_validate(source, target)
    train = data[data[SPLIT_COLUMN] == "train"]
    test = data[data[SPLIT_COLUMN] == "test"]

    predicted = [
        str(label)
        for label in fit_predict(train[features], train[target], test[features])
    ]
    actual = test[target].astype(str).tolist()
    ids = test[ID_COLUMN].tolist()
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
