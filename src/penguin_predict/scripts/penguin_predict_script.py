"""Command-line interface for the penguin_predict package."""

import click

from penguin_predict.predictor import hello_world


@click.command()
@click.option("--message", prompt="message", help="Type a message to say")
@click.version_option()
def penguin_predict_cli(message):
    """Example script. This function is referenced in setup.cfg"""
    click.echo(hello_world(message))
