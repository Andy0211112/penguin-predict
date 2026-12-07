"""Command-line interface for the penguin_predict package."""

import json

import click

from penguin_predict.predictor import predict_species


@click.command()
@click.option(
    "--input",
    "input_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="CSV with id, split, species and the four body measurements.",
)
@click.version_option()
def penguin_predict_cli(input_path):
    """Predict species for the test rows of a CSV and print JSON results."""
    try:
        result = predict_species(input_path)
    except ValueError as err:
        raise click.ClickException(str(err)) from err
    click.echo(json.dumps(result, indent=2))
