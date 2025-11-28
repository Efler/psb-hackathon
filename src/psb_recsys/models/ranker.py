from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import polars as pl
from catboost import CatBoostRanker, Pool


@dataclass
class RankerConfig:
    cat_features: Sequence[str]
    numerical_features: Sequence[str]
    params: dict


class CatBoostRankerWrapper:
    def __init__(self, config: RankerConfig):
        self.config = config
        self.model = CatBoostRanker(**config.params)

    def _build_pool(self, frame: pl.DataFrame) -> Pool:
        columns = ["user_id", "label", *self.config.cat_features, *self.config.numerical_features]
        if "als_score" not in self.config.numerical_features:
            columns.append("als_score")
        df = frame.select(columns).to_pandas()
        feature_cols = [col for col in columns if col not in {"user_id", "label"}]
        cat_ids = [feature_cols.index(col) for col in self.config.cat_features if col in feature_cols]
        return Pool(
            data=df[feature_cols],
            label=df["label"],
            group_id=df["user_id"],
            cat_features=cat_ids,
        )

    def fit(self, frame: pl.DataFrame, eval_frame: pl.DataFrame | None = None) -> None:
        train_pool = self._build_pool(frame)
        eval_set = self._build_pool(eval_frame) if eval_frame is not None else None
        self.model.fit(train_pool, eval_set=eval_set, use_best_model=eval_frame is not None)

    def predict(self, frame: pl.DataFrame) -> pl.DataFrame:
        pool = self._build_pool(frame)
        preds = self.model.predict(pool)
        df = frame.select(["user_id", "item_id"]).with_columns(pl.Series(name="score", values=preds))
        return df

    def save(self, path: str | Path) -> None:
        self.model.save_model(path)

    @classmethod
    def load(cls, path: str | Path, config: RankerConfig) -> "CatBoostRankerWrapper":
        wrapper = cls(config)
        wrapper.model.load_model(path)
        return wrapper

