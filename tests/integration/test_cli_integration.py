"""Integration tests: run the CLI on the committed sample CSV."""

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from penguin_predict.scripts.penguin_predict_script import penguin_predict_cli

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "penguins_small.csv"


def test_cli_on_sample_csv():
    result = CliRunner().invoke(penguin_predict_cli, ["--input", str(SAMPLE)])
    assert result.exit_code == 0, result.output
    output = json.loads(result.output)
    assert output["n_train"] == 30
    assert output["n_test"] == 9
    assert output["accuracy"] == pytest.approx(output["n_correct"] / 9)


def test_cli_rejects_missing_column(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("id,split\n1,train\n")
    result = CliRunner().invoke(penguin_predict_cli, ["--input", str(bad)])
    assert result.exit_code != 0
    assert "Missing required column" in result.output


IRIS = Path(__file__).resolve().parents[2] / "data" / "iris_split.csv"


def test_cli_on_iris():
    result = CliRunner().invoke(penguin_predict_cli, ["--input", str(IRIS)])
    assert result.exit_code == 0, result.output
    output = json.loads(result.output)
    assert output["n_train"] == 105
    assert output["n_test"] == 45
