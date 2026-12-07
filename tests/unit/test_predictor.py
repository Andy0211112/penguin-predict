"""Unit tests for penguin_predict.predictor (tiny hand-written inputs)."""

import io

import pytest

from penguin_predict.predictor import load_and_validate, predict_labels

HEADER = "id,split,species,bill_length_mm,bill_depth_mm,flipper_length_mm,body_mass_g"
GOOD_ROWS = [
    "1,train,Adelie,39.1,18.7,181,3750",
    "2,train,Adelie,38.6,21.2,191,3800",
    "3,train,Gentoo,46.1,13.2,211,4500",
    "4,train,Gentoo,50.0,16.3,230,5700",
    "5,test,Adelie,37.8,18.3,174,3400",
    "6,test,Gentoo,48.7,14.1,210,4450",
]
OTHER_DATASET = (
    "id,split,label,x1,x2\n"
    "1,train,a,0.1,1.0\n"
    "2,train,a,0.2,1.1\n"
    "3,train,b,5.0,9.0\n"
    "4,train,b,5.2,9.1\n"
    "5,test,a,0.15,1.05\n"
    "6,test,b,5.1,9.05\n"
)


def make_csv(rows=None, header=HEADER):
    """Return an in-memory CSV file object."""
    rows = GOOD_ROWS if rows is None else rows
    return io.StringIO(header + "\n" + "\n".join(rows) + "\n")


def rows_with(index, new_row):
    """Copy GOOD_ROWS with one row replaced."""
    rows = list(GOOD_ROWS)
    rows[index] = new_row
    return rows


def test_valid_input_passes():
    data, features = load_and_validate(make_csv())
    assert len(data) == 6
    assert features == [
        "bill_length_mm",
        "bill_depth_mm",
        "flipper_length_mm",
        "body_mass_g",
    ]


@pytest.mark.parametrize(
    "header, rows, message",
    [
        (HEADER.replace("species", "label"), GOOD_ROWS, "Missing required column"),
        (HEADER, rows_with(4, "5,test,Adelie,,18.3,174,3400"), "Missing values"),
        (HEADER, rows_with(4, "5,valid,Adelie,37.8,18.3,174,3400"), "may only"),
        (HEADER, rows_with(4, "5,test,Adelie,abc,18.3,174,3400"), "numeric"),
        (HEADER, rows_with(4, "1,test,Adelie,37.8,18.3,174,3400"), "unique"),
        (HEADER, GOOD_ROWS[:4], "at least one 'train' row"),
        (HEADER, [r.replace("Gentoo", "Adelie") for r in GOOD_ROWS], "two classes"),
        ("id,split,species", ["1,train,a", "2,test,b"], "feature column"),
    ],
)
def test_invalid_input_raises(header, rows, message):
    with pytest.raises(ValueError, match=message):
        load_and_validate(make_csv(rows, header))


def test_predict_labels_output_shape():
    result = predict_labels(make_csv())
    assert result["n_train"] == 4
    assert result["n_test"] == 2
    assert [row["id"] for row in result["predictions"]] == [5, 6]
    assert {row["predicted"] for row in result["predictions"]} <= {"Adelie", "Gentoo"}
    assert result["accuracy"] == pytest.approx(result["n_correct"] / 2)


def test_predict_labels_is_repeatable():
    assert predict_labels(make_csv()) == predict_labels(make_csv())


def test_other_dataset_with_custom_target():
    result = predict_labels(io.StringIO(OTHER_DATASET), target="label")
    assert result["n_test"] == 2
    assert [row["id"] for row in result["predictions"]] == [5, 6]
    assert {row["predicted"] for row in result["predictions"]} <= {"a", "b"}
