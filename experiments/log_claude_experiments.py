"""Log Claude's OFC 2027 experiments into MLflow and register the models.

Run from the repository root while the MLflow server is running:

    uv run mlflow server --host 127.0.0.1 --port 8080        # separate terminal
    uv run python experiments/log_claude_experiments.py

Creates five experiments (optical EDA, optical validation, DAS validation,
Kaggle submissions, model registry) and registered models with versions and
descriptions. Running it again skips runs that are already logged.
"""

import argparse
import json
from pathlib import Path

import mlflow
import mlflow.onnx
import mlflow.pyfunc
import numpy as np
import onnx
import pandas as pd
from mlflow.tracking import MlflowClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REGISTRY_EXPERIMENT = "ofc-model-registry"
LOG_TAG = "claude_log_id"
MICROSECONDS = 1_000_000


class TrafficCycleModel(mlflow.pyfunc.PythonModel):
    """Vehicle probability from the absolute query time only (traffic-light cycle).

    Input: a DataFrame with the column query_time_us. Output: probability per row.
    Allowed by the competition hosts for all four columns: frozen after training
    on the Day 1 labels, evaluated at the absolute test query times.
    """

    def __init__(self, params, positives_s):
        self.params = params
        self.positives_s = np.asarray(positives_s, dtype=float)

    def _phase_distance(self, times_s, period):
        diff = times_s[:, None] - self.positives_s[None, :] + period / 2
        return diff % period - period / 2

    def predict(self, context, model_input, params=None):
        times_us = np.asarray(model_input["query_time_us"], dtype=np.int64)
        times_s = times_us / MICROSECONDS
        p = self.params
        if p["kind"] == "kernel":
            distance = self._phase_distance(times_s, p["period_s"])
            score = np.exp(-0.5 * (distance / p["bandwidth_s"]) ** 2).sum(axis=1)
            return np.clip(score / p["norm"], 0.0, 1.0)
        if p["kind"] == "growing":
            cycles = np.abs(times_s - p["centre_s"]) / p["period_s"]
            width = np.sqrt(p["bandwidth0_s"] ** 2 + (cycles * p["period_sigma_s"]) ** 2)
            distance = self._phase_distance(times_s, p["period_s"])
            score = (
                np.exp(-0.5 * (distance / width[:, None]) ** 2) / width[:, None]
            ).sum(1)
            return np.clip(score / p["norm"], 0.0, 1.0)
        period_us = p["period_s"] * MICROSECONDS
        angle = 2 * np.pi * ((times_us - p["anchor_us"]) % period_us) / period_us
        scale = p["second_scale"]
        features = np.column_stack(
            [
                np.sin(angle),
                np.cos(angle),
                scale * np.sin(2 * angle),
                scale * np.cos(2 * angle),
            ]
        )
        logit = features @ np.asarray(p["coef"]) + p["intercept"]
        return 1.0 / (1.0 + np.exp(-logit))


CYCLE_VERSIONS = [
    (
        "traffic_cycle_kernel",
        "kernel_bw5",
        "v1: Gaussian kernel around the 42 training vehicle times on the cycle phase, "
        "period 96.1 s, bandwidth 5 s. Used in submission_cycle_prior (public 0.223).",
    ),
    (
        "traffic_cycle_kernel",
        "kernel_bw8",
        "v2: same, bandwidth 8 s. Optical columns of submission_cycle_wide and V4-V9 "
        "(best public V9 0.2983).",
    ),
    (
        "traffic_cycle_kernel",
        "growing",
        "v3: kernel whose width grows with distance from the training data: "
        "sqrt(5^2 + (cycles * 1.07)^2) s, period 96.1 +- 1.07 s from a bootstrap over "
        "11 platoons. 7.6-14 s on public, 15-20 s on private. "
        "Used in V10 (public 0.2956).",
    ),
    (
        "traffic_cycle_harmonic",
        "harmonic",
        "v1: logistic regression on sin/cos of the phase plus a second harmonic "
        "(period 96 s chosen by penalised loss). Best in forward-in-time checks "
        "(rolling 0.174, fixed 0.229) but public 0.20 in submission_harmonic_clock.",
    ),
]
REGISTERED_DESCRIPTIONS = {
    "traffic_cycle_kernel": "Time-only vehicle prior from the traffic-light cycle "
    "(about 96 s) estimated on Day 1 labels. Input: query_time_us.",
    "traffic_cycle_harmonic": "Time-only vehicle prior: logistic regression on "
    "harmonics of the cycle phase. Input: query_time_us.",
    "das_detector_cnn": "Task 1 CNN on DAS windows [3, 47, 160] (480-740 m, 8 s). "
    "Validation AP 0.47 (GPU run, 6 vehicles); public 0.121 as part of submission.csv.",
    "pm1000_detector_cnn": "Task 2 CNN on PM1000 features [9, 1, 80]. Validation AP at "
    "chance level (label-shift control gives the same AP).",
    "coherent_detector_cnn": "Task 2 CNN on coherent receiver features [12, 1, 80]. "
    "Chance level.",
    "fusion_detector_cnn": "Task 3 CNN on PM1000 + coherent features [21, 1, 80]. "
    "Chance level.",
}
ONNX_MODELS = [
    ("das_detector_cnn", "models/das_detector.onnx"),
    ("pm1000_detector_cnn", "models/pm1000_detector.onnx"),
    ("coherent_detector_cnn", "models/coherent_detector.onnx"),
    ("fusion_detector_cnn", "models/fusion_detector.onnx"),
]


def already_logged(client, experiment_name, log_id):
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        return False
    found = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.{LOG_TAG} = '{log_id}' and attributes.status = 'FINISHED'",
    )
    return len(found) > 0


def log_results(client, records):
    for record in records:
        log_id = f"{record['experiment']}/{record['name']}"
        if already_logged(client, record["experiment"], log_id):
            continue
        mlflow.set_experiment(record["experiment"])
        with mlflow.start_run(run_name=record["name"], description=record["description"]):
            mlflow.set_tags({LOG_TAG: log_id, "author": "claude", **record["tags"]})
            if record["params"]:
                mlflow.log_params(record["params"])
            if record["metrics"]:
                mlflow.log_metrics(record["metrics"])
            for relative in record["artifacts"]:
                path = ROOT / relative
                if path.is_file():
                    mlflow.log_artifact(str(path))
        print("logged", log_id)


def describe(client, name, version, text):
    client.update_model_version(name, version, description=text)


def ensure_registered(client, name):
    try:
        client.get_registered_model(name)
    except mlflow.exceptions.MlflowException:
        client.create_registered_model(name)
    client.update_registered_model(name, description=REGISTERED_DESCRIPTIONS[name])


def register_models(client, cycle_params):
    mlflow.set_experiment(REGISTRY_EXPERIMENT)
    example = pd.DataFrame({"query_time_us": [1794578173000000, 1794578174000000]})
    for name, key, text in CYCLE_VERSIONS:
        log_id = f"model/{name}/{key}"
        if already_logged(client, REGISTRY_EXPERIMENT, log_id):
            continue
        ensure_registered(client, name)
        with mlflow.start_run(run_name=f"{name}-{key}", description=text):
            mlflow.set_tags({LOG_TAG: log_id, "author": "claude"})
            mlflow.log_params({k: v for k, v in cycle_params[key].items() if k != "coef"})
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=TrafficCycleModel(
                    cycle_params[key], cycle_params["positives_s"]
                ),
                input_example=example,
                registered_model_name=name,
            )
        describe(client, name, info.registered_model_version, text)
        print("registered", name, "version", info.registered_model_version)
    for name, relative in ONNX_MODELS:
        path = ROOT / relative
        log_id = f"model/{name}"
        if not path.is_file() or already_logged(client, REGISTRY_EXPERIMENT, log_id):
            if not path.is_file():
                print("skip", name, "- no file", relative, "(run dvc pull first)")
            continue
        ensure_registered(client, name)
        text = REGISTERED_DESCRIPTIONS[name]
        with mlflow.start_run(run_name=name, description=text) as run:
            mlflow.set_tags({LOG_TAG: log_id, "author": "claude", "file": relative})
            version = log_onnx(client, name, path, run.info.run_id)
        describe(client, name, version, text)
        print("registered", name, "version", version)
    set_aliases(client)


def log_onnx(client, name, path, run_id):
    """Log an ONNX model and register it; returns the new version number.

    mlflow.onnx needs onnxruntime. Without it, the .onnx file is logged as an
    artifact and registered directly from the run.
    """
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        mlflow.log_artifact(str(path), artifact_path="model")
        # A direct artifact URI: with runs:/... the server resolves the run itself,
        # which can hang on a local server.
        source = mlflow.get_artifact_uri("model")
        version = client.create_model_version(name, source, run_id=run_id)
        return version.version
    info = mlflow.onnx.log_model(
        onnx.load(str(path)), name="model", registered_model_name=name
    )
    return info.registered_model_version


def set_aliases(client):
    """champion = optical model of the best public submission (V9), challenger = V10."""
    versions = {
        int(v.version): v
        for v in client.search_model_versions("name = 'traffic_cycle_kernel'")
    }
    if len(versions) >= 3:
        ordered = sorted(versions)
        client.set_registered_model_alias("traffic_cycle_kernel", "champion", ordered[1])
        client.set_registered_model_alias(
            "traffic_cycle_kernel", "challenger", ordered[2]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient(args.tracking_uri)
    records = json.loads((HERE / "claude_experiments.json").read_text(encoding="utf-8"))
    cycle_params = json.loads((HERE / "cycle_models.json").read_text(encoding="utf-8"))
    log_results(client, records)
    register_models(client, cycle_params)
    print("Done. Open", args.tracking_uri)


if __name__ == "__main__":
    main()
