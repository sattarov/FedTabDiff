"""Convenience wrapper around the packaged CLI.

Equivalent to:  fedtabdiff --config configs/default.yaml
"""
from fedtabdiff.main import cli

if __name__ == '__main__':
    cli()