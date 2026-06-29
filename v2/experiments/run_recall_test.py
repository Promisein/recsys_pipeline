"""Run the one-time frozen recall test evaluation.

Example:
``python -m v2.experiments.run_recall_test --config v2/config/recall.yaml --frozen v2/experiments/runs/<id>/frozen_config.json``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from v2.experiments.run_recall_experiment import _json_default, run_frozen_test


def main() -> None:
    """Parse CLI arguments, run frozen test, and print artifact paths as JSON."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    arguments = parser.parse_args()
    result = run_frozen_test(arguments.config, arguments.frozen)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
