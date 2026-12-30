"""BikeFlow scheduled MLOps loop.

Daily (cheap): check S3 for the next monthly trip labels; when present,
download/extend targets, evaluate the active model on new labels, match logged
predictions to the new outcomes, read drift state and write the MLOps state.

Then the train/gate task runs conditionally: if fresh labels or a drift alert
requires it, it trains the next candidate with the validated recipe, logs the
experiment (MLflow when configured), runs the identical-row promotion gate, and
leaves activation off unless explicitly enabled. Drift alone never bypasses the
promotion gate.
"""

from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

COMMON = (
    "--models /app/data/models "
    "--mapping /app/reports/first-session/station_mapping.csv "
    "--weather-cache /app/data/raw/weather_ext "
    "--reports-dir /app/reports "
    "--state-out /app/data/mlops/state.json"
)

with DAG(
    dag_id="bikeflow_mlops",
    description="Monthly label check, outcome evaluation, conditional retrain and promotion gate",
    start_date=datetime(2026, 12, 24),
    schedule="30 5 * * *",
    catchup=False,
    max_active_runs=1,
    tags=["bikeflow", "mlops"],
) as dag:
    evaluate = BashOperator(
        task_id="mlops_evaluate_outcomes",
        bash_command=(
            f"cd /app && bikeflow --data-dir /app/data "
            f"mlops-cycle --evaluate-only {COMMON}"
        ),
    )
    retrain = BashOperator(
        task_id="mlops_retrain_and_promotion_gate",
        bash_command=(
            f"cd /app && bikeflow --data-dir /app/data "
            f"mlops-cycle --skip-evaluate {COMMON} "
            "--trees ${BIKEFLOW_MLOPS_TREES:-1200} "
            "--num-leaves 63 --min-child-samples 80 --colsample 0.8"
        ),
    )
    evaluate >> retrain
