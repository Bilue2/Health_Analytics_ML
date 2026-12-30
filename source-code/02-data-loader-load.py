from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR.parent / "data"

def load(data_dir: Path = DEFAULT_DATA_DIR):
    datasets = {}
    health_path = data_dir / "health_indicators.parquet"

    if health_path.exists():
        datasets["health_indicators"] = pd.read_parquet(health_path)


    if not datasets:
        raise FileNotFoundError(
            f"No supported dataset files found in {data_dir}. "
            "Run `python -m health.pull_all` to download the dataset."
        )

    return datasets