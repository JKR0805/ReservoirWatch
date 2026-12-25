"""Experiment settings from configs/experiment.yaml."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
