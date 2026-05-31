# Production-like Airflow контур для ВКР

Эта папка описывает, как исследовательский пайплайн можно было бы развернуть ближе к промышленной схеме:

```text
Kaggle CSV
    ↓
PostgreSQL raw schema
    ↓
Airflow DAG
    ↓
feature engineering / scoring / risk segmentation
    ↓
PostgreSQL mart schema
    ↓
Apache Superset
```

В отличие от локального исследовательского варианта, здесь данные сначала загружаются в PostgreSQL как в операционную или аналитическую базу, после чего Airflow запускает обработку и обновляет витрины.

## Структура

```text
airflow_prod_like/
├── dags/
│   └── churn_prod_pipeline_dag.py
├── scripts/
│   ├── validate_kaggle_files.py
│   ├── load_raw_to_postgres.py
│   ├── export_raw_to_generated.py
│   ├── load_marts_to_postgres.py
│   └── smoke_check_postgres_marts.py
├── sql/
│   └── init_schemas.sql
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Что делает DAG

```text
validate_kaggle_files
        ↓
load_raw_to_postgres
        ↓
export_raw_to_generated
        ↓
train_models
        ↓
calibrate_risk_segments
        ↓
build_superset_marts
        ↓
load_marts_to_postgres
        ↓
smoke_check_postgres_marts
```

## Где лежат входные данные

Ожидается, что готовый датасет Kaggle расположен в:

```text
data/kaggle/
```

Файлы:

```text
users.csv
movies.csv
watch_history.csv
search_logs.csv
recommendation_logs.csv
reviews.csv
```

## Запуск через Docker Compose

```bash
cd airflow_prod_like
docker compose up airflow-init
docker compose up
```

Airflow UI:

```text
http://localhost:8080
```

Логин и пароль:

```text
airflow / airflow
```

PostgreSQL:

```text
host: localhost
port: 5433
database: churn_dwh
user: churn_user
password: churn_password
```

## Как подключить Superset к PostgreSQL

В Superset можно создать новое подключение:

```text
postgresql+psycopg2://churn_user:churn_password@localhost:5433/churn_dwh
```

Основные таблицы для дашбордов будут лежать в схеме `mart`:

```text
mart.user_churn_mart
mart.dashboard_risk_monthly
mart.dashboard_high_risk_features
mart.dashboard_driver_economics
mart.dashboard_lifecycle_value_matrix
mart.dashboard_priority_users
```

## Как это описывать в ВКР

В рамках ВКР реализован локальный прототип пайплайна, а данная папка показывает, как он может быть перенесен в промышленный контур. Airflow отвечает за оркестрацию задач, PostgreSQL выступает как хранилище сырых данных и аналитических витрин, а Superset подключается к mart-слою для визуализации результатов.
