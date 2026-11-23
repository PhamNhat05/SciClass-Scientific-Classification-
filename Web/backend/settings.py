import os
import tomllib
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = WEB_DIR.parent
# Gói mô hình ghép do Model/SciClass.ipynb xuất (5 nhóm → nếu là bài nghiên cứu thì 6 lĩnh vực).
SCICLASS_DIR = Path(os.environ.get("SCICLASS_MODEL_DIR", PROJECT_DIR / "Model" / "artifacts" / "sciclass")).resolve()
# Mô hình tin báo 4 nhóm cũ, chỉ dùng khi chưa có gói SciClass.
MODEL_DIR = Path(os.environ.get("NEWS_MODEL_DIR", PROJECT_DIR / "Model" / "artifacts" / "news")).resolve()
with (WEB_DIR / "config.toml").open("rb") as config:
    LIMITS = tomllib.load(config)
