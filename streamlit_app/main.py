from __future__ import annotations

import argparse
from functools import lru_cache
from typing import Any

import polars as pl
import streamlit as st

from psb_recsys.config import load_config
from psb_recsys.models.als import ALSRecommender
from psb_recsys.models.ranker import CatBoostRankerWrapper, RankerConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default="configs/inference.yaml")
    args, _ = parser.parse_known_args()
    return args


@st.cache_resource
def load_artifacts(config_path: str) -> tuple[dict[str, Any], ALSRecommender, CatBoostRankerWrapper, pl.DataFrame, pl.DataFrame]:
    config = load_config(config_path)
    artifacts = config["artifacts"]

    ranker_config = RankerConfig(
        cat_features=config["ranker"]["cat_features"],
        numerical_features=config["ranker"]["numerical_features"],
        params=config["ranker"]["model"],
    )
    als_model = ALSRecommender.load(artifacts["als_model_dir"])
    ranker = CatBoostRankerWrapper.load(artifacts["catboost_model_path"], config=ranker_config)
    user_profiles = pl.read_parquet(artifacts["user_profiles_path"])
    item_profiles = pl.read_parquet(artifacts["item_profiles_path"])
    return config, als_model, ranker, user_profiles, item_profiles


def ensure_features(frame: pl.DataFrame, ranker_config: RankerConfig) -> pl.DataFrame:
    df = frame
    for feature in ranker_config.cat_features:
        if feature not in df.columns:
            df = df.with_columns(pl.lit("unknown").alias(feature))
    for feature in ranker_config.numerical_features:
        if feature not in df.columns:
            df = df.with_columns(pl.lit(0.0).alias(feature))
    return df


def main() -> None:
    args = parse_args()
    config, als_model, ranker, user_profiles, item_profiles = load_artifacts(args.config)
    inference_cfg = config["inference"]
    ranker_config = RankerConfig(
        cat_features=config["ranker"]["cat_features"],
        numerical_features=config["ranker"]["numerical_features"],
        params=config["ranker"]["model"],
    )

    st.title("PSB Banking Recommender")
    user_ids = user_profiles["user_id"].to_list()
    default_id = inference_cfg.get("default_user_ids", user_ids[:1])
    selected_user = st.sidebar.selectbox("User", user_ids, index=user_ids.index(default_id[0]) if default_id else 0)
    top_k = st.sidebar.slider("Top K", min_value=1, max_value=10, value=inference_cfg.get("top_k", 5))

    candidates = als_model.recommend(selected_user, n=top_k * 3)
    if candidates.is_empty():
        st.warning("No candidates for this user (cold start).")
        return

    dataset = (
        candidates.join(user_profiles, on="user_id", how="left")
        .join(item_profiles, on="item_id", how="left")
        .fill_null(0)
    )
    dataset = ensure_features(dataset, ranker_config)
    scored = ranker.predict(dataset).sort("score", descending=True).head(top_k)

    st.subheader("User profile snapshot")
    user_profile = user_profiles.filter(pl.col("user_id") == selected_user)
    st.dataframe(user_profile.to_pandas())

    st.subheader("Next Best Offers")
    st.dataframe(scored.to_pandas())

    if inference_cfg.get("explain_top_features", 0) > 0:
        st.subheader("Feature importance")
        importances = ranker.model.get_feature_importance(prettified=True)
        st.dataframe(importances.head(inference_cfg["explain_top_features"]))


if __name__ == "__main__":
    main()

