"""Load the project configuration from ``configs/config.yaml``."""

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    """Read and validate the YAML configuration used by project scripts."""
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    try:
        with config_path.open(encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configuration file not found: {config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError(f"Configuration file must contain a YAML mapping: {config_path}")

    required = {
        "project": ("name",),
        "market": ("target_ticker", "market_ticker"),
        "strategy": ("initial_capital",),
        "forecast": ("horizon",),
    }
    missing = [f"{section}.{key}" for section, keys in required.items()
               for key in keys
               if not isinstance(config.get(section), dict) or key not in config[section]]
    if missing:
        raise ValueError("Missing required configuration keys: " + ", ".join(missing))

    return config
