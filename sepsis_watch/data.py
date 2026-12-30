"""Load PhysioNet 2019 .psv files into one table, cached as parquet."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SIGNALS, STATIC

COLUMNS = SIGNALS + STATIC + ["ICULOS", "SepsisLabel"]


def hospital_of(path: Path) -> str:
    """Folder name decides; patient ids starting with p1 belong to set B in the original release."""
    folder = path.parent.name.lower()
    if folder.endswith("b"):
        return "B"
    if folder.endswith("a"):
        return "A"
    return "B" if path.stem.startswith("p1") else "A"


def _read(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, sep="|", usecols=COLUMNS)[COLUMNS].astype("float32")
    d.insert(0, "pid", path.stem)
    d.insert(1, "hospital", hospital_of(path))
    d.insert(2, "hour", np.arange(len(d)))
    return d


def load(raw_dir: str | Path) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    cache = raw_dir / "all_patients.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    files = sorted(raw_dir.rglob("*.psv"))
    if not files:
        raise FileNotFoundError(f"No .psv files under {raw_dir}. See README, step 2.")
    with ThreadPoolExecutor(8) as ex:
        df = pd.concat(ex.map(_read, files), ignore_index=True)
    df["SepsisLabel"] = df["SepsisLabel"].astype("int8")
    df.to_parquet(cache)
    return df
