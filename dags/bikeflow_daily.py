"""BikeFlow daily orchestration DAG (lightweight: drift, prune, promotion check).

Collection stays in its own 60-second service/container rather than Airflow.
The DAG reuses the project's CLI installed in docker/airflow.Dockerfile.
"""

from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="bikeflow_daily",
    description="BikeFlow drift check, prediction retention and promotion gate hint",
    start_date=datetime(2026, 12, 24),
    schedule="15 4 * * *",
    catchup=False,
    max_active_runs=1,
    tags=["bikeflow"],
) as dag:
    drift = BashOperator(
        task_id="drift_check",
        bash_command="bikeflow drift-check --out /app/data/drift_latest.json",
    )
    prune = BashOperator(
        task_id="prune_predictions",
        bash_command="bikeflow prune-predictions",
    )
    promotion = BashOperator(
        task_id="promotion_gate_note",
        bash_command=(
            "echo 'Run bikeflow promotion-gate --candidate <version> --active <version> "
            "--targets data/processed/v3 --start ... --end ... when a new candidate exists'"
        ),
    )
    drift >> promotion
    prune >> promotion
