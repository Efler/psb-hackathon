from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import polars as pl

from data_contracts import validate_frame


@dataclass(frozen=True)
class DateRange:
    start: datetime
    end: datetime

    @classmethod
    def from_strings(cls, start: str, end: str) -> "DateRange":
        return cls(
            start=datetime.fromisoformat(start),
            end=datetime.fromisoformat(end),
        )

    def contains_str(self, candidate: str) -> bool:
        try:
            dt = datetime.fromisoformat(candidate[:10])
        except ValueError:
            return True
        return self.start <= dt <= self.end


def _list_partitions(path: str | Path, date_range: DateRange | None) -> list[str]:
    directory = Path(path)
    if not directory.exists():
        raise FileNotFoundError(f"Directory does not exist: {directory}")

    files = sorted(directory.glob("*.pq"))
    if not files:
        raise FileNotFoundError(f"No parquet partitions found in {directory}")

    if date_range is None:
        return [str(file) for file in files]

    filtered = [str(file) for file in files if date_range.contains_str(file.stem)]
    if not filtered:
        raise FileNotFoundError(f"No partitions match {date_range} in {directory}")
    return filtered


def load_partitioned_dataset(
    path: str | Path,
    *,
    schema_name: str,
    date_range: DateRange | None = None,
    columns: Sequence[str] | None = None,
    lazy: bool = True,
) -> pl.DataFrame | pl.LazyFrame:
    files = _list_partitions(path, date_range)
    frame: pl.DataFrame | pl.LazyFrame
    if lazy:
        frame = pl.scan_parquet(files, columns=list(columns) if columns else None)
    else:
        frame = pl.read_parquet(files, columns=list(columns) if columns else None)
    validate_frame(frame, schema_name)
    return frame


def load_reference_table(
    path: str | Path,
    *,
    schema_name: str,
    columns: Sequence[str] | None = None,
) -> pl.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Reference parquet not found: {file_path}")
    frame = pl.read_parquet(file_path, columns=list(columns) if columns else None)
    validate_frame(frame, schema_name)
    return frame


def concat_lazy_frames(frames: Iterable[pl.LazyFrame]) -> pl.LazyFrame:
    frames = list(frames)
    if not frames:
        raise ValueError("No frames provided for concatenation")
    return pl.concat(frames)

