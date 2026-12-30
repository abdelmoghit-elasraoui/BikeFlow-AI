"""BikeFlow daily operations DAG (drift, prediction retention).

Collection stays in its own 60-second service/container rather than Airflow.
Monthly label checking, outcome evaluation, conditional retraining and the
promotion gate live in ``bikeflow_mlops.py``.
"""

from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="bikeflow_daily",
    description="BikeFlow drift check and prediction retention",
    start_date=datetime(2026, 12, 24),
    schedule="15 4 * * *",
    catchup=False,
    max_active_runs=1,
    tags=["bikeflow"],
) as dag:
    drift = BashOperator(
        task_id="drift_check",
        bash_command=(
            "cd /app && bikeflow --data-dir /app/data drift-check "
            "--out /app/data/drift_latest.json"
        ),
    )
    prune = BashOperator(
        task_id="prune_predictions",
        bash_command=(
            "cd /app && bikeflow --data-dir /app/data prune-predictions"
        ),
    )
    drift >> prune
