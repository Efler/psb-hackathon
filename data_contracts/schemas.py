from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping

import polars as pl


@dataclass(frozen=True)
class ColumnSchema:
    name: str
    dtype: str
    nullable: bool = True
    description: str | None = None


@dataclass(frozen=True)
class TableSchema:
    name: str
    columns: tuple[ColumnSchema, ...]

    def required_columns(self) -> set[str]:
        return {column.name for column in self.columns}


def _col(name: str, dtype: str, *, nullable: bool = True, description: str | None = None) -> ColumnSchema:
    return ColumnSchema(name=name, dtype=dtype, nullable=nullable, description=description)


SCHEMAS: Dict[str, TableSchema] = {
    "retail_events": TableSchema(
        name="retail_events",
        columns=(
            _col("timestamp", "datetime[μs]", nullable=False),
            _col("user_id", "u64", nullable=False),
            _col("item_id", "str", nullable=False),
            _col("brand_id", "u64", nullable=False),
            _col("subdomain", "str"),
            _col("action_type", "str"),
            _col("os", "str"),
            _col("price", "f64"),
            _col("count", "f64"),
        ),
    ),
    "retail_items": TableSchema(
        name="retail_items",
        columns=(
            _col("item_id", "str", nullable=False),
            _col("brand_id", "u64", nullable=False),
            _col("category", "str"),
            _col("subcategory", "str"),
            _col("price", "f64"),
            _col("embedding", "list[f32]"),
        ),
    ),
    "payments_events": TableSchema(
        name="payments_events",
        columns=(
            _col("timestamp", "datetime[μs]", nullable=False),
            _col("user_id", "u64", nullable=False),
            _col("brand_id", "u64", nullable=False),
            _col("price", "f64", nullable=False),
            _col("action_type", "str", description="transaction"),
        ),
    ),
    "payments_receipts": TableSchema(
        name="payments_receipts",
        columns=(
            _col("timestamp", "datetime[μs]", nullable=False),
            _col("user_id", "u64", nullable=False),
            _col("brand_id", "u64", nullable=False),
            _col("approximate_item_id", "str"),
            _col("count", "f64"),
            _col("price", "f64"),
            _col("transaction_hash", "str"),
        ),
    ),
    "marketplace_events": TableSchema(
        name="marketplace_events",
        columns=(
            _col("timestamp", "datetime[μs]", nullable=False),
            _col("user_id", "u64", nullable=False),
            _col("item_id", "str", nullable=False),
            _col("brand_id", "u64", nullable=False),
            _col("subdomain", "str"),
            _col("action_type", "str"),
            _col("os", "str"),
            _col("price", "f64"),
            _col("count", "f64"),
        ),
    ),
    "marketplace_items": TableSchema(
        name="marketplace_items",
        columns=(
            _col("item_id", "str", nullable=False),
            _col("brand_id", "u64", nullable=False),
            _col("category", "str"),
            _col("subcategory", "str"),
            _col("price", "f64"),
            _col("embedding", "list[f32]"),
        ),
    ),
    "users": TableSchema(
        name="users",
        columns=(
            _col("user_id", "u64", nullable=False),
            _col("socdem_cluster", "u8"),
            _col("region", "u8"),
        ),
    ),
    "brands": TableSchema(
        name="brands",
        columns=(
            _col("brand_id", "u64", nullable=False),
            _col("embedding", "list[f32]"),
        ),
    ),
}


POLARS_DTYPES: Mapping[str, pl.DataType] = {
    "u64": pl.UInt64,
    "u32": pl.UInt32,
    "u8": pl.UInt8,
    "i64": pl.Int64,
    "f64": pl.Float64,
    "f32": pl.Float32,
    "str": pl.Utf8,
    "datetime[μs]": pl.Datetime("us"),
    "list[f32]": pl.List(pl.Float32),
}


def validate_frame(frame: pl.DataFrame | pl.LazyFrame, schema_name: str) -> None:
    """Validate presence of columns and (basic) dtype compliance for a given schema."""

    if schema_name not in SCHEMAS:
        raise KeyError(f"Unknown schema '{schema_name}'. Available: {list(SCHEMAS)}")

    schema = SCHEMAS[schema_name]
    available_cols = set(frame.columns) if isinstance(frame, pl.DataFrame) else set(frame.schema.keys())
    missing = schema.required_columns() - available_cols
    if missing:
        raise ValueError(f"{schema_name}: missing columns {sorted(missing)}")

    # Only check dtypes that Polars exposes (LazyFrame schema is Mapping[str, DataType])
    schema_mapping = frame.schema if isinstance(frame, pl.LazyFrame) else {c: frame.schema[c] for c in frame.columns}
    mismatched: list[str] = []
    for column in schema.columns:
        expected = POLARS_DTYPES.get(column.dtype)
        actual = schema_mapping.get(column.name)
        if expected is None or actual is None:
            continue
        if actual != expected:
            mismatched.append(f"{column.name} (expected {expected}, got {actual})")

    if mismatched:
        raise TypeError(f"{schema_name}: dtype mismatch -> {', '.join(mismatched)}")


def ensure_schema(frame: pl.DataFrame | pl.LazyFrame, needed_columns: Iterable[str]) -> pl.DataFrame | pl.LazyFrame:
    present = set(frame.columns) if isinstance(frame, pl.DataFrame) else set(frame.schema.keys())
    missing = set(needed_columns) - present
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return frame

