from __future__ import annotations

import math

import polars as pl


def _rank(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.sort(["user_id", "score"], descending=[False, True]).with_columns(
        pl.col("score").rank("dense", descending=True).over("user_id").alias("rank")
    )


def precision_at_k(frame: pl.DataFrame, k: int) -> float:
    ranked = _rank(frame)
    topk = ranked.filter(pl.col("rank") <= k)
    per_user = topk.group_by("user_id").agg(pl.mean("label").alias("precision"))
    return per_user["precision"].mean() if per_user.height > 0 else 0.0


def ndcg_at_k(frame: pl.DataFrame, k: int) -> float:
    ranked = _rank(frame).filter(pl.col("rank") <= k)
    ranked = ranked.with_columns(
        ((2 ** pl.col("label")) - 1) / pl.log(pl.col("rank") + 1, base=2).alias("gain")
    )
    dcg = ranked.group_by("user_id").agg(pl.sum("gain").alias("dcg"))

    ideal = (
        frame.sort(["user_id", "label"], descending=[False, True])
        .with_columns(pl.col("label").rank("dense", descending=True).over("user_id").alias("ideal_rank"))
        .filter(pl.col("ideal_rank") <= k)
        .with_columns(((2 ** pl.col("label")) - 1) / pl.log(pl.col("ideal_rank") + 1, base=2).alias("ideal_gain"))
        .group_by("user_id")
        .agg(pl.sum("ideal_gain").alias("idcg"))
    )

    merged = dcg.join(ideal, on="user_id", how="inner")
    merged = merged.with_columns((pl.col("dcg") / pl.col("idcg").clip_min(1e-9)).alias("ndcg"))
    return merged["ndcg"].mean() if merged.height > 0 else 0.0

