# PSB AI Challenge — Banking Product Recommender

Полноценный пайплайн двухэтапной рекомендательной системы (ALS генерация кандидатов → CatBoost ранкер) с упором на Polars и разделённые домены `Retail`, `Payments`, `Marketplace`.

## Возможности

- Загрузка и валидация партиционированных Parquet-данных всех доменов через Polars lazy API.
- Обогащённые профили пользователей/товаров (категории, бренды, spend buckets, контекст).
- Генератор кандидатов на implicit-фидбэках (ALS + fallback популярности по сегментам).
- CatBoost ранкер с таргетом «конверсия» и расчётом precision@k / NDCG.
- Экспорт артефактов и запуск Streamlit-приложения с NBO

## Структура репозитория

```
configs/           # YAML-конфиги для тренировки и инференса
data_contracts/    # Cхемы и валидация колонок
src/psb_recsys/    # Вся логика: data → features → models → pipelines
streamlit_app/     # UI
artifacts/         # Папка для сохранённых моделей/витрин (ignored)
reports/           # Offline отчёты / метрики (ignored)
```

### Конфиги

- `configs/base.yaml` — пути к данным (Google Drive), общие параметры профилей и метрик.
- `configs/train.yaml` — детали сэмплирования, веса действий, настройки ALS/CatBoost.
- `configs/inference.yaml` — пути к артефактам и опции Streamlit.


## Локальный инференс и UI

```bash
# CLI батч-инференс
python -m psb_recsys.pipelines.offline_infer --config configs/inference.yaml --user_ids 101 202 303

# Streamlit (использует те же артефакты)
streamlit run streamlit_app/main.py -- --config configs/inference.yaml
```

## Примечания

- Все загрузчики построены на Polars lazy-вью (`pl.scan_parquet`) и умеют работать с дневными партициями.
- Для холодного старта используется популярность по комбинациям `(region, socdem_cluster, subdomain)` из справочников `users.pq`.
- Метрики precision@k и NDCG находятся в `psb_recsys.evaluation.metrics`.
- В `reports/` автоматически появляются markdown-отчёты после обучения
