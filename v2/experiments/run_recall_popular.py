"""Run only the time-decay popular recall channel for debugging."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from v2.experiments.run_recall_channel_debug import _json_default, run_channel_debug


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=("validation", "test"), default="validation")
    arguments = parser.parse_args()
    result = run_channel_debug(
        arguments.config, stage=arguments.stage, channel="popular"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
