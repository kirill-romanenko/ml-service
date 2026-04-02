# ML Service

ML-сервис с двумя независимыми компонентами:

- `inference` — FastAPI-сервис для предсказаний, health check и переключения модели
- `train` — одноразовый training job, который обучает модель, валидирует метрики, при необходимости подбирает гиперпараметры через Optuna и публикует новую версию в локальный registry

Оба сервиса используют общий preprocessing. Модели и metadata сохраняются в локальный файловый registry в `model_registry/`.

## Структура

- `src/common` — общий код: preprocessing, config, registry, modeling
- `src/inference` — FastAPI inference service
- `src/training` — логика обучения и деплоя модели
- `data/raw` — входные данные
- `model_registry/models/<version>` — сохранённые модели, metadata и Optuna artifacts
- `tests` — pytest-тесты

## Основной pipeline

1. `train` читает датасет из `DATASET_PATH`
2. Оценивает baseline-модель через `StratifiedKFold` с `CV_SPLITS` из `.env`
3. Если включён `ENABLE_HYPERPARAM_TUNING=true`, запускает Optuna и сравнивает tuned-модель с baseline
4. Для деплоя выбирается только лучшая из них
5. Кандидат проходит thresholds по `pr_auc`, `roc_auc`, `f1`
6. Кандидат сравнивается с текущей active model
7. Если модель лучше, она обучается на всех данных, сохраняется в registry и `inference` получает reload

## Конфигурация

Все основные настройки лежат в `.env`.

Наиболее важные параметры:

- `DATASET_PATH` — путь к CSV с данными
- `MODEL_REGISTRY_PATH` — путь к локальному registry
- `CV_SPLITS` — число сплитов для всей CV-оценки train flow
- `ENABLE_HYPERPARAM_TUNING` — включить/выключить Optuna
- `OPTUNA_N_TRIALS` — число trial для Optuna
- `MODEL_VALIDATION_MIN_PR_AUC`, `MODEL_VALIDATION_MIN_ROC_AUC`, `MODEL_VALIDATION_MIN_F1` — минимальные пороги метрик
- `TRAIN_NOTIFY_URL` — внутренний endpoint reload для inference

## Запуск без Docker

Установка зависимостей:

```bash
uv sync
```

Запуск inference:

```bash
uv run uvicorn src.inference.app:app --host 0.0.0.0 --port 8000
```

Запуск train job:

```bash
uv run python -m src.training.main
```

Запуск тестов:

```bash
uv run pytest
```

## Запуск с Docker

Первый запуск или запуск после изменения кода:

```bash
docker compose up -d --build inference
docker compose run --rm --build train
```

Если изменился только `.env`, а код контейнеров не менялся:

```bash
docker compose up -d inference
docker compose run --rm train
```

Что делают команды:

- `docker compose up -d inference` — запускает или пересоздаёт inference-контейнер с текущими значениями из `.env`
- `docker compose run --rm train` — запускает одноразовый train-контейнер и удаляет его после завершения
- флаг `--build` нужен только когда менялся код, зависимости или Dockerfile
