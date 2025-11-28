from __future__ import annotations

from datetime import datetime, timezone
from typing import Mapping

import polars as pl


def build_user_profiles(
    events: pl.DataFrame,
    payments: pl.DataFrame,
    user_attrs: pl.DataFrame,
    *,
    recency_windows_days: list[int],
) -> pl.DataFrame:
    """Aggregate multi-domain signals into compact user profiles."""

    if events.is_empty() and payments.is_empty():
        raise ValueError("No events or payments available to build user profiles")

    now_ts = datetime.now(tz=timezone.utc)
    events = events.with_columns(
        pl.col("timestamp").alias("event_ts"),
        pl.col("price").fill_null(0.0),
    )
    payments = payments.with_columns(pl.col("price").fill_null(0.0))

    # Interaction stats
    interaction_stats = (
        events.group_by("user_id")
        .agg(
            pl.count().alias("events_total"),
            pl.n_unique("item_id").alias("unique_items"),
            pl.n_unique("brand_id").alias("unique_brands"),
            pl.mean("price").alias("user_avg_price"),
            pl.max("event_ts").alias("last_event_ts"),
        )
        .with_columns(
            (pl.lit(now_ts, dtype=pl.Datetime(time_unit="us", time_zone="UTC")) - pl.col("last_event_ts")).dt.seconds()
            / 3600.0
        )
        .rename({"last_event_ts": "user_last_event_age_hours"})
    )

    # Spend per recency window
    recency_aggs = []
    for days in recency_windows_days:
        window_alias = f"user_spend_{days}d"
        recency_aggs.append(
            pl.when(
                pl.col("timestamp") >= pl.lit(now_ts, dtype=pl.Datetime(time_unit="us", time_zone="UTC"))
                - pl.duration(days=days)
            )
            .then(pl.col("price"))
            .otherwise(0.0)
            .sum()
            .alias(window_alias)
        )

    spend_stats = payments.group_by("user_id").agg(
        pl.sum("price").alias("user_total_spend"),
        *recency_aggs,
    )

    profile = (
        user_attrs.join(interaction_stats, on="user_id", how="left")
        .join(spend_stats, on="user_id", how="left")
        .with_columns(
            pl.col("events_total").fill_null(0),
            pl.col("user_total_spend").fill_null(0.0),
        )
    )
    return profile


def build_item_profiles(
    retail_items: pl.DataFrame,
    marketplace_items: pl.DataFrame,
    brand_embeddings: pl.DataFrame,
) -> pl.DataFrame:
    """Merge catalogs and align brand embeddings."""

    all_items = pl.concat([retail_items, marketplace_items], how="vertical").unique("item_id")
    profile = all_items.join(brand_embeddings, on="brand_id", how="left", suffix="_brand")
    return profile


def prepare_training_frame(
    candidates: pl.DataFrame,
    target_events: pl.DataFrame,
    user_profiles: pl.DataFrame,
    item_profiles: pl.DataFrame,
    *,
    target_actions: set[str],
) -> pl.DataFrame:
    """Label ALS candidates with binary target and attach profiles."""

    action_col = "raw_action_type" if "raw_action_type" in target_events.columns else "action_type"

    positives = (
        target_events.filter(pl.col(action_col).is_in(list(target_actions)))
        .select(["user_id", "item_id"])
        .unique()
        .with_columns(pl.lit(1).alias("label"))
    )

    dataset = (
        candidates.join(positives, on=["user_id", "item_id"], how="left")
        .with_columns(pl.col("label").fill_null(0))
        .join(user_profiles, on="user_id", how="left")
        .join(item_profiles, on="item_id", how="left")
        .fill_null(0)
    )
    return dataset

