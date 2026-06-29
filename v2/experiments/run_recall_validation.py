"""Run recall validation hyperparameter search and freeze the selected config.

Example:
``python -m v2.experiments.run_recall_validation --config v2/config/recall.yaml``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from v2.experiments.run_recall_experiment import _json_default, run_validation


def main() -> None:
    """Parse CLI arguments, run validation, and print artifact paths as JSON."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args()
    result = run_validation(arguments.config)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
