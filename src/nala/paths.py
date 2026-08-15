"""Repository path helpers. Override NALA_ROOT via environment variable."""

from __future__ import annotations

import os
from pathlib import Path

# NaLA/src/nala/paths.py -> repo root is parents[2]
NALA_ROOT = Path(os.environ.get("NALA_ROOT", Path(__file__).resolve().parents[2])).resolve()

SRC_DIR = NALA_ROOT / "src"
CONFIGS_DIR = NALA_ROOT / "configs"
ENCODERS_DIR = NALA_ROOT / "checkpoints" / "encoders"
OUTPUTS_DIR = NALA_ROOT / "outputs"

DEEPSPEED_CONFIG = CONFIGS_DIR / "deepspeed" / "ds_config.json"
DEEPSPEED_STEP2_CONFIG = CONFIGS_DIR / "deepspeed" / "ds_config_step2.json"

DEFAULT_DATA_ROOT = Path(os.environ.get("NALA_DATA_ROOT", NALA_ROOT / "data"))
DEFAULT_CHECKPOINT = os.environ.get("NALA_CHECKPOINT", "")
DEFAULT_TOKENIZER = os.environ.get("NALA_TOKENIZER", "")


def encoder_path(name: str) -> str:
    return str(ENCODERS_DIR / name)


def data_path(*parts: str) -> str:
    return str(DEFAULT_DATA_ROOT.joinpath(*parts))
