"""Simple helper to visualize metrics.json produced by train_hw3_3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics_json", type=Path)
    args = parser.parse_args()
    with args.metrics_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    print("Configuration:")
    for key, value in data["config"].items():
        print(f"  {key}: {value}")
    print("\nEvaluation:")
    for key, value in data["metrics"].items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
