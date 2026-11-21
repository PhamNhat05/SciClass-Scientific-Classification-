import os
import tomllib
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = WEB_DIR.parent
MODEL_DIR = Path(os.environ.get("NEWS_MODEL_DIR", PROJECT_DIR / "Model" / "artifacts")).resolve()
with (WEB_DIR / "config.toml").open("rb") as config:
    LIMITS = tomllib.load(config)
