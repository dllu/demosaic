"""Export only selected inference weights, architecture and source hash for the normal CLI."""

import argparse
from pathlib import Path

from demosaic.inference_checkpoint import export

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(export(args.source, args.destination))
