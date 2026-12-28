"""Practice data validation and retries with a synthetic batch of 16 scores."""

from datetime import timedelta

from airflow.sdk import Param, dag, get_current_context, task

from fleetwatch import release


@dag(
    dag_id="fleetwatch_release",
    description="Practice comparing two alert cutoffs on a synthetic batch.",
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["fleetwatch", "practice"],
    params={
        "cutoff": Param(0.30, type="number", minimum=0, maximum=1),
        "batch": Param("demo", enum=["demo", "validation"]),
        "problem": Param("none", enum=["none", "temporary", "bad_score"]),
    },
)
def release_practice():
    @task(retries=1, retry_delay=timedelta(seconds=10))
    def read_batch():
        context = get_current_context()
        params = context["params"]
        return release.read_batch(params["batch"], params["problem"], context["ti"].try_number)

    @task
    def proposed_flags(scores):
        return release.flag_engines(scores, get_current_context()["params"]["cutoff"])

    scores = task(release.check_batch, multiple_outputs=False)(read_batch())
    current = task(release.flag_engines, task_id="current_flags")(scores, release.CURRENT_CUTOFF)
    task(release.compare, multiple_outputs=False)(current, proposed_flags(scores))


release_practice()
