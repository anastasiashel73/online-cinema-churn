# Kaggle Pipeline для ВКР

Эта папка содержит чистую версию скриптов для работы с готовым датасетом Kaggle:

`Online Cinema User Behavior and Churn Dataset`  
https://www.kaggle.com/datasets/katewolf1/online-cinema-user-behavior-and-churn-dataset

В этой версии пайплайна датасет считается внешним готовым источником. Скрипты не создают датасет, а только:

1. Проверяют и копируют CSV-файлы Kaggle в рабочую директорию проекта.
2. Обучают и сравнивают модели прогнозирования оттока.
3. Формируют бизнес-сегменты риска.
4. Строят аналитические витрины для Apache Superset.
5. Создают дашборды для маркетинговой и продуктовой аналитики.

## Ожидаемая структура входных данных

По умолчанию скрипт ожидает CSV-файлы в папке `data/kaggle/`:

```text
data/kaggle/users.csv
data/kaggle/movies.csv
data/kaggle/watch_history.csv
data/kaggle/search_logs.csv
data/kaggle/recommendation_logs.csv
data/kaggle/reviews.csv
```

Можно указать другой путь через параметр `--input-dir`.

## Порядок запуска

```bash
python kaggle_pipeline/00_prepare_kaggle_dataset.py --input-dir data/kaggle
FEATURE_MODE=no_leakage python kaggle_pipeline/01_train_models.py
python kaggle_pipeline/02_calibrate_risk_segments.py
python kaggle_pipeline/03_build_superset_marts.py
SUPERSET_CONFIG_PATH=/Users/masya/model/superset_config.py .venv-superset/bin/python kaggle_pipeline/04_setup_superset_dashboards.py
SUPERSET_CONFIG_PATH=/Users/masya/model/superset_config.py .venv-superset/bin/superset run -h 127.0.0.1 -p 8088
```

## Основные результаты

```text
generated/model_report.json
generated/superset/user_churn_mart.csv
generated/superset/churn_marketing_dashboard.sqlite
generated/superset/dashboard_*.csv
```

## Логика потока данных

```text
Kaggle CSV
    ↓
00_prepare_kaggle_dataset.py
    ↓
generated/*.csv
    ↓
01_train_models.py
    ↓
generated/model_report.json
    ↓
02_calibrate_risk_segments.py
    ↓
generated/superset/user_churn_mart.csv
    ↓
03_build_superset_marts.py
    ↓
generated/superset/churn_marketing_dashboard.sqlite
    ↓
04_setup_superset_dashboards.py
    ↓
Apache Superset dashboards
```
