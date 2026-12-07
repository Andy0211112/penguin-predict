"""Command-line interface for the penguin_predict package."""

import json

import click

from penguin_predict.predictor import DEFAULT_TARGET, predict_labels


@click.command()
@click.option(
    "--input",
    "input_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="CSV with id, split, the target column and numeric feature columns.",
)
@click.option(
    "--target",
    default=DEFAULT_TARGET,
    show_default=True,
    help="Name of the column to predict.",
)
@click.version_option()
def penguin_predict_cli(input_path, target):
    """Predict the target for the test rows of a CSV and print JSON results."""
    try:
        result = predict_labels(input_path, target)
    except ValueError as err:
        raise click.ClickException(str(err)) from err
    click.echo(json.dumps(result, indent=2))
