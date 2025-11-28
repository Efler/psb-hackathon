from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from psb_recsys.config import load_config
from psb_recsys.models.als import ALSRecommender
from psb_recsys.models.ranker import CatBoostRankerWrapper, RankerConfig
from psb_recsys.utils.io import ensure_dir
from psb_recsys.utils.logging import configure_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline inference for trained recommender")
    parser.add_argument("--config", required=True, help="Path to inference YAML config")
    parser.add_argument("--user_ids", nargs="*", type=int, default=None, help="User IDs for prediction override")
    parser.add_argument("--top_k", type=int, default=None, help="Override number of recommendations per user")
    return parser.parse_args()


def ensure_features(frame: pl.DataFrame, config: RankerConfig) -> pl.DataFrame:
    df = frame
    for feature in config.cat_features:
        if feature not in df.columns:
            df = df.with_columns(pl.lit("unknown").alias(feature))
    for feature in config.numerical_features:
        if feature not in df.columns:
            df = df.with_columns(pl.lit(0.0).alias(feature))
    return df


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    configure_logging()

    artifacts = config["artifacts"]
    inference_cfg = config["inference"]
    top_k = args.top_k or inference_cfg["top_k"]
    requested_users = args.user_ids or inference_cfg.get("default_user_ids", [])
    if not requested_users:
        raise ValueError("Specify --user_ids or set inference.default_user_ids in the config")

    ranker_config = RankerConfig(
        cat_features=config["ranker"]["cat_features"],
        numerical_features=config["ranker"]["numerical_features"],
        params=config["ranker"]["model"],
    )

    als_model = ALSRecommender.load(artifacts["als_model_dir"])
    ranker = CatBoostRankerWrapper.load(artifacts["catboost_model_path"], config=ranker_config)
    user_profiles = pl.read_parquet(artifacts["user_profiles_path"])
    item_profiles = pl.read_parquet(artifacts["item_profiles_path"])

    candidates = als_model.recommend_batch(requested_users, n=top_k * 2)
    if candidates.is_empty():
        logger.warning("No ALS candidates generated for users: %s", requested_users)
        return

    dataset = (
        candidates.join(user_profiles, on="user_id", how="left")
        .join(item_profiles, on="item_id", how="left")
        .fill_null(0)
    )
    dataset = ensure_features(dataset, ranker_config)

    predictions = ranker.predict(dataset)
    predictions = predictions.sort(["user_id", "score"], descending=[False, True])
    predictions = predictions.with_columns(
        pl.col("score").rank("dense", descending=True).over("user_id").alias("rank")
    ).filter(pl.col("rank") <= top_k)

    output_dir = ensure_dir(artifacts["dir"])
    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    output_path = output_dir / f"predictions_{timestamp}.parquet"
    predictions.write_parquet(output_path)
    logger.info("Saved predictions to %s", output_path)


if __name__ == "__main__":
    main()

