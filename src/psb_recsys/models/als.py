from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import polars as pl
from implicit.als import AlternatingLeastSquares
from scipy import sparse

from psb_recsys.utils.io import ensure_dir


@dataclass
class InteractionMatrix:
    matrix: sparse.csr_matrix
    user_mapping: dict[int, int]
    item_mapping: dict[str, int]


def build_interaction_matrix(
    events: pl.DataFrame,
    weights: Mapping[str, float],
) -> InteractionMatrix:
    if events.is_empty():
        raise ValueError("Received empty events frame for ALS training")

    weighted = events.with_columns(
        pl.col("action_type")
        .map_dict(weights, default=0.0)
        .alias("weight")
    ).filter(pl.col("weight") > 0)

    aggregated = (
        weighted.group_by(["user_id", "item_id"])
        .agg(pl.col("weight").sum().alias("weight"))
    )

    user_ids = aggregated.get_column("user_id").to_list()
    item_ids = aggregated.get_column("item_id").to_list()
    weights_col = aggregated.get_column("weight").to_list()

    unique_users = {user_id: idx for idx, user_id in enumerate(sorted(set(user_ids)))}
    unique_items = {item_id: idx for idx, item_id in enumerate(sorted(set(item_ids)))}

    rows = np.array([unique_users[u] for u in user_ids], dtype=np.int32)
    cols = np.array([unique_items[i] for i in item_ids], dtype=np.int32)
    data = np.array(weights_col, dtype=np.float32)

    shape = (len(unique_users), len(unique_items))
    matrix = sparse.coo_matrix((data, (rows, cols)), shape=shape).tocsr()
    return InteractionMatrix(matrix=matrix, user_mapping=unique_users, item_mapping=unique_items)


class ALSRecommender:
    def __init__(self, *, factors: int = 128, regularization: float = 0.02, iterations: int = 20, alpha: float = 30.0):
        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            calculate_training_loss=True,
        )
        self.alpha = alpha
        self.user_mapping: dict[int, int] = {}
        self.item_mapping: dict[str, int] = {}
        self._user_items: sparse.csr_matrix | None = None

    def fit(self, matrix: InteractionMatrix) -> None:
        scaled = (matrix.matrix * self.alpha).tocsr()
        self.model.fit(scaled)
        self.user_mapping = matrix.user_mapping
        self.item_mapping = matrix.item_mapping
        self._user_items = scaled

    def recommend(self, user_id: int, *, n: int, filter_items: list[str] | None = None) -> pl.DataFrame:
        if user_id not in self.user_mapping:
            return pl.DataFrame({"user_id": [], "item_id": [], "als_score": []})
        user_idx = self.user_mapping[user_id]
        recommended, scores = self.model.recommend(
            user_idx,
            user_items=self._user_items,
            N=n,
            filter_items=[self.item_mapping[item] for item in filter_items or [] if item in self.item_mapping],
        )
        reverse_items = {idx: item for item, idx in self.item_mapping.items()}
        return pl.DataFrame(
            {
                "user_id": [user_id] * len(recommended),
                "item_id": [reverse_items[idx] for idx in recommended],
                "als_score": scores,
            }
        )

    def recommend_batch(self, user_ids: list[int], *, n: int) -> pl.DataFrame:
        frames = [self.recommend(user_id, n=n) for user_id in user_ids]
        if not frames:
            return pl.DataFrame(schema={"user_id": pl.UInt64, "item_id": pl.Utf8, "als_score": pl.Float64})
        return pl.concat(frames, how="vertical")

    def save(self, directory: str | Path) -> None:
        directory = ensure_dir(directory)
        np.savez(directory / "user_factors.npz", self.model.user_factors)
        np.savez(directory / "item_factors.npz", self.model.item_factors)
        (directory / "user_mapping.json").write_text(json.dumps(self.user_mapping), encoding="utf-8")
        (directory / "item_mapping.json").write_text(json.dumps(self.item_mapping), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "ALSRecommender":
        directory = Path(directory)
        recommender = cls()
        recommender.model.user_factors = np.load(directory / "user_factors.npz")["arr_0"]
        recommender.model.item_factors = np.load(directory / "item_factors.npz")["arr_0"]
        recommender.user_mapping = json.loads((directory / "user_mapping.json").read_text())
        recommender.item_mapping = json.loads((directory / "item_mapping.json").read_text())
        return recommender

