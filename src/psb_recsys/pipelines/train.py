from __future__ import annotations

import argparse
import logging
from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl

from psb_recsys.config import load_config
from psb_recsys.data.loader import DateRange, load_partitioned_dataset, load_reference_table
from psb_recsys.evaluation.metrics import ndcg_at_k, precision_at_k
from psb_recsys.features.profiles import build_item_profiles, build_user_profiles, prepare_training_frame
from psb_recsys.models.als import ALSRecommender, build_interaction_matrix
from psb_recsys.models.ranker import CatBoostRankerWrapper, RankerConfig
from psb_recsys.utils.io import ensure_dir, write_parquet
from psb_recsys.utils.logging import configure_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train two-stage recommender (ALS + CatBoost)")
    parser.add_argument("--config", required=True, help="Path to train YAML config")
    parser.add_argument(
        "--sample_fraction",
        type=float,
        default=None,
        help="Optional override for config.data.sample_fraction",
    )
    return parser.parse_args()


def collect_frame(frame: pl.DataFrame | pl.LazyFrame, fraction: float, seed: int) -> pl.DataFrame:
    if isinstance(frame, pl.LazyFrame):
        if fraction < 1.0:
            frame = frame.sample(fraction, with_replacement=False, seed=seed)
        return frame.collect()
    if fraction < 1.0:
        return frame.sample(fraction=fraction, with_replacement=False, seed=seed)
    return frame


def normalize_event_frame(frame: pl.DataFrame, domain: str) -> pl.DataFrame:
    defaults = {
        "price": pl.lit(0.0),
        "count": pl.lit(0.0),
        "subdomain": pl.lit(None, dtype=pl.Utf8),
        "os": pl.lit(None, dtype=pl.Utf8),
    }
    typed_defaults = {
        "timestamp": pl.lit(None, dtype=pl.Datetime("us")),
        "user_id": pl.lit(None, dtype=pl.UInt64),
        "item_id": pl.lit(None, dtype=pl.Utf8),
        "brand_id": pl.lit(None, dtype=pl.UInt64),
        "action_type": pl.lit(None, dtype=pl.Utf8),
    }

    for col, expr in defaults.items():
        if col not in frame.columns:
            frame = frame.with_columns(expr.alias(col))
    for col, expr in typed_defaults.items():
        if col not in frame.columns:
            frame = frame.with_columns(expr.alias(col))
    return frame.with_columns(
        pl.col("action_type").alias("raw_action_type"),
        (pl.lit(domain) + pl.lit(":") + pl.col("action_type")).alias("action_type"),
        pl.lit(domain).alias("domain"),
    )


def build_weights_map(config: dict[str, Any]) -> dict[str, float]:
    weights_config = config.get("interaction_weights", {})
    weight_map: dict[str, float] = {}
    for domain, actions in weights_config.items():
        for action, weight in actions.items():
            weight_map[f"{domain}:{action}"] = float(weight)
    return weight_map


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.sample_fraction:
        config.setdefault("data", {})["sample_fraction"] = args.sample_fraction

    configure_logging()
    logger.info("Loaded config from %s", args.config)

    data_cfg = config["data"]
    date_range = DateRange.from_strings(data_cfg["partitions"]["start"], data_cfg["partitions"]["end"])
    sample_fraction = float(data_cfg.get("sample_fraction", 1.0))
    seed = config["project"]["seed"]
    use_lazy = bool(data_cfg.get("use_polars_scan", True))

    # Load domain data
    retail_events = load_partitioned_dataset(
        data_cfg["retail"]["events_path"], schema_name="retail_events", date_range=date_range, lazy=use_lazy
    )
    marketplace_events = load_partitioned_dataset(
        data_cfg["marketplace"]["events_path"], schema_name="marketplace_events", date_range=date_range, lazy=use_lazy
    )
    receipt_events = load_partitioned_dataset(
        data_cfg["payments"]["receipts_path"],
        schema_name="payments_receipts",
        date_range=date_range,
        lazy=use_lazy,
    )
    payments_events = load_partitioned_dataset(
        data_cfg["payments"]["events_path"],
        schema_name="payments_events",
        date_range=date_range,
        lazy=use_lazy,
    )

    retail_events = collect_frame(retail_events, sample_fraction, seed)
    marketplace_events = collect_frame(marketplace_events, sample_fraction, seed)
    receipt_events = collect_frame(receipt_events, sample_fraction, seed)
    payments_events = collect_frame(payments_events, sample_fraction, seed)

    users = load_reference_table(data_cfg["users_path"], schema_name="users")
    brands = load_reference_table(data_cfg["brands_path"], schema_name="brands")
    retail_items = load_reference_table(data_cfg["retail"]["items_path"], schema_name="retail_items")
    marketplace_items = load_reference_table(data_cfg["marketplace"]["items_path"], schema_name="marketplace_items")

    # Prepare unified events for ALS + ranking
    marketplace_normalized = normalize_event_frame(marketplace_events, "marketplace")
    retail_normalized = normalize_event_frame(retail_events, "retail")
    receipts_normalized = normalize_event_frame(
        receipt_events.rename({"approximate_item_id": "item_id"}).with_columns(pl.lit("transaction").alias("action_type")),
        "payments",
    )

    combined_events = pl.concat(
        [retail_normalized, marketplace_normalized, receipts_normalized],
        how="vertical",
    )

    holdout_days = config["evaluation"]["holdout_days"]
    max_ts = combined_events["timestamp"].max()
    if max_ts is None:
        raise ValueError("No timestamps found in combined events")
    cutoff_ts = max_ts - timedelta(days=holdout_days)
    train_events = combined_events.filter(pl.col("timestamp") < cutoff_ts)
    holdout_events = combined_events.filter(pl.col("timestamp") >= cutoff_ts)

    # User/item profiles
    user_profiles = build_user_profiles(
        train_events,
        payments_events,
        users,
        recency_windows_days=config["features"]["recency_windows_days"],
    )
    item_profiles = build_item_profiles(retail_items, marketplace_items, brands)

    # ALS candidate generation
    weight_map = build_weights_map(config)
    interaction_matrix = build_interaction_matrix(train_events.select(["user_id", "item_id", "action_type"]), weight_map)
    als_model = ALSRecommender(**config["als"])
    als_model.fit(interaction_matrix)
    unique_users = holdout_events.select("user_id").unique().get_column("user_id").to_list()
    candidates = als_model.recommend_batch(unique_users, n=config["als"]["top_k_candidates"])

    # Training frame for CatBoost
    target_actions = set(config["ranker"]["target_positive_actions"])
    training_frame = prepare_training_frame(
        candidates,
        holdout_events,
        user_profiles,
        item_profiles,
        target_actions=target_actions,
    )

    ranker_config = RankerConfig(
        cat_features=config["ranker"]["cat_features"],
        numerical_features=config["ranker"]["numerical_features"],
        params=config["ranker"]["model"],
    )

    for feature in ranker_config.cat_features:
        if feature not in training_frame.columns:
            training_frame = training_frame.with_columns(pl.lit("unknown").alias(feature))
    for feature in ranker_config.numerical_features:
        if feature not in training_frame.columns:
            training_frame = training_frame.with_columns(pl.lit(0.0).alias(feature))

    # Simple hash-based split by user
    training_frame = training_frame.with_columns(
        (pl.col("user_id").hash(seed=seed) % 5).alias("fold")
    )
    train_df = training_frame.filter(pl.col("fold") != 0)
    val_df = training_frame.filter(pl.col("fold") == 0)

    ranker = CatBoostRankerWrapper(ranker_config)
    ranker.fit(train_df, eval_frame=val_df)

    val_predictions = ranker.predict(val_df).join(val_df.select(["user_id", "item_id", "label"]), on=["user_id", "item_id"])
    metrics = {
        f"precision@{k}": precision_at_k(val_predictions, k) for k in config["evaluation"]["k_values"]
    }
    metrics.update({f"ndcg@{k}": ndcg_at_k(val_predictions, k) for k in config["evaluation"]["k_values"]})
    logger.info("Validation metrics: %s", metrics)

    # Persist artifacts
    artifacts_dir = ensure_dir(config["artifacts"]["dir"])
    als_model.save(config["artifacts"]["als_model_dir"])
    ranker.save(config["artifacts"]["catboost_model_path"])
    write_parquet(user_profiles, config["artifacts"]["user_profiles_path"])
    write_parquet(item_profiles, config["artifacts"]["item_profiles_path"])

    report_path = ensure_dir(config["artifacts"]["reports_dir"]) / "offline_eval.md"
    report_lines = ["# Offline evaluation\n", "| metric | value |", "| --- | --- |"]
    report_lines += [f"| {name} | {value:.4f} |" for name, value in metrics.items()]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    logger.info("Artifacts saved to %s", artifacts_dir)


if __name__ == "__main__":
    main()

