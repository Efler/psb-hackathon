from __future__ import annotations

from pathlib import Path
from typing import Iterable

import polars as pl


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_parquet(df: pl.DataFrame, path: str | Path, *, compression: str = "zstd") -> None:
    path = Path(path)
    ensure_dir(path.parent)
    df.write_parquet(path, compression=compression)


def read_parquet(path: str | Path, columns: Iterable[str] | None = None) -> pl.DataFrame:
    return pl.read_parquet(path, columns=list(columns) if columns else None)

