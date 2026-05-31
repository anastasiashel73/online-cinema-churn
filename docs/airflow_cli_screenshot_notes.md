# Airflow CLI: материалы для скриншота пайплайна

Для фиксации пайплайна Apache Airflow без запуска web-интерфейса был использован CLI Airflow.

Команда проверки доступных DAG:

```bash
AIRFLOW_HOME=/Users/masya/model/generated/airflow_home \
AIRFLOW__CORE__DAGS_FOLDER=/Users/masya/model/airflow_prod_like/dags \
AIRFLOW__CORE__LOAD_EXAMPLES=False \
.venv-airflow/bin/airflow dags list
```

Команда вывода структуры задач:

```bash
AIRFLOW_HOME=/Users/masya/model/generated/airflow_home \
AIRFLOW__CORE__DAGS_FOLDER=/Users/masya/model/airflow_prod_like/dags \
AIRFLOW__CORE__LOAD_EXAMPLES=False \
.venv-airflow/bin/airflow tasks list online_cinema_churn_prod_pipeline --tree
```

Полученная структура DAG:

```text
<Task(BashOperator): validate_kaggle_files>
    <Task(BashOperator): load_raw_to_postgres>
        <Task(BashOperator): export_raw_to_generated>
            <Task(BashOperator): train_models>
                <Task(BashOperator): calibrate_risk_segments>
                    <Task(BashOperator): build_superset_marts>
                        <Task(BashOperator): load_marts_to_postgres>
                            <Task(BashOperator): smoke_check_postgres_marts>
```

Команда генерации графа DAG:

```bash
AIRFLOW_HOME=/Users/masya/model/generated/airflow_home \
AIRFLOW__CORE__DAGS_FOLDER=/Users/masya/model/airflow_prod_like/dags \
AIRFLOW__CORE__LOAD_EXAMPLES=False \
.venv-airflow/bin/airflow dags show online_cinema_churn_prod_pipeline \
  --save generated/airflow_home/online_cinema_churn_prod_pipeline.png
```

Сформированный файл:

`generated/airflow_home/online_cinema_churn_prod_pipeline.png`

Рекомендуемая подпись:

Рисунок 3.36 – DAG-пайплайн Apache Airflow для подготовки данных, обучения модели и обновления аналитических витрин

