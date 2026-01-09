from pathlib import Path

import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CONFIG_DIR = ROOT_DIR / "configs"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

DEFAULT_PARAMS_PATH = CONFIG_DIR / "params.yaml"


def load_params(params_path: Path = DEFAULT_PARAMS_PATH) -> dict:
    with params_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)
