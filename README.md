# Fibre-optic vehicle detection

Author: Nina Sukhnat

## Problem Statement

Detect road vehicles that pass a railway bridge, using only the signal of an optical fibre laid
along the road. The fibre works as a long chain of vibration sensors: a **distributed acoustic
sensing (DAS)** interrogator sends laser pulses into it and measures how the optical phase changes
at every point of the fibre. A passing vehicle shakes the ground and leaves a trace in this signal.

For every second of a recording the model answers: **did a road vehicle pass during this
second?** Such a detector can turn existing telecom fibres into a cheap traffic counter that
works in any light and weather and does not film people.

This is a supervised binary classification problem on 2D signal data (fibre location × time).

### Context: the OFC 2027 ML Challenge

The task and the data come from the
[OFC 2027 ML Challenge – Fibre-Optic Vehicle Detection](https://ofc-ml-challenge.github.io/ofc-2027-ml-challenge/),
run by the University of Bristol (Smart Internet Lab) for the OFC 2027 conference. Three
co-located optical fibres follow the same road route in Bristol, UK, near a railway bridge. Each
fibre is read by a different instrument:

| Instrument                   | What it records                                                              | Sampling                               |
| ---------------------------- | ---------------------------------------------------------------------------- | -------------------------------------- |
| DAS                          | Mean phase and RMS phase fluctuation at points along the fibre (16-bit PNGs) | Raw 10 kHz, image bins of about 50 ms  |
| PM1000 polarisation analyser | Normalised Stokes parameters, optical power, degree of polarisation          | About 43 irregular readings per second |
| Coherent receiver            | Two relative Stokes vectors per waveform burst                               | About one burst per second             |

The challenge has three tasks and four prediction columns: DAS detection (`p_das`), detection
with each polarisation instrument alone (`p_pm1000`, `p_coherent`) and fusion of the two
polarisation instruments (`p_fusion`). The leaderboard score is

```
Score = [AP_DAS + (AP_PM1000 + AP_coherent) / 2 + AP_fusion] / 3
```

The official rules that matter for this project:

- for every query, only sensor data available **at or before the query time** may be used, with at
  most **120 seconds of history**;
- video and reference labels may not be used at inference;
- every query must get a probability, even when the sensor data are missing or invalid;
- the test set has 1,110 query seconds (673 public, 437 private), 180 of them are scored in each
  period; the organisers also plan a final check on recordings from unseen dates.

Important dates of the challenge: data release on 2 December 2026, submission deadline on
30 January 2027, finalists on 15 February 2027, winners at OFC 2027 (7-11 March 2027).

This homework project solves only **Task 1 (DAS)**; the reasons are given in the Data section.

## Input and Output Data Format

The model takes a folder in the competition format:

- `DAS/UTC_*/` - one folder per recording chunk (about 60 s). Each chunk has two 16-bit grayscale
  PNG images - mean optical phase and phase fluctuation RMS - and `metadata.json` with the time
  edges of every column and the constants to decode pixels. Rows are fibre locations (1,102),
  columns are time bins of 50 ms. Pixel value `0` marks invalid data.
- `query_index.csv` - the seconds to predict, with the columns `query_id` and `query_time_us`
  (Unix time in microseconds).

For every query the model uses **only the data recorded at or before the query time** (a window
of the last 8 seconds), as the competition rules require.

The model saves predictions as a UTF-8 CSV file with a header row and commas as separators. Each
query has one output row with 2 columns:

- `query_id` - the query identifier from `query_index.csv`;
- `p_das` - the probability (from 0 to 1) that a vehicle passed during this second.

Queries with missing or invalid DAS data still get a prediction: missing values are filled with
the training mean.

## Metrics

The main metric is **Average Precision (AP)**, the same metric as in the competition. It fits a
task with strong class imbalance better than accuracy: a model that always says "no vehicle" has
95% accuracy but AP ≈ 0.05.

Additional metrics:

- ROC AUC;
- F1 score at the threshold 0.5.

My initial target is AP ≥ 0.3 on the validation part (6 times better than random).

## Validation

Only the training split has labels: 840 consecutive seconds, 42 of them with a vehicle. The labels
of the public and private test sets are hidden by the organisers.

Neighbouring seconds look almost the same, so a random split would leak information. I use a
**chronological split**: the first 80% of seconds (672) for training and the last 20% (168, with
6 vehicle seconds) for validation. The normalisation statistics are computed only on the training
part.

To ensure reproducibility, I use a fixed random seed (`seed` in `configs/config.yaml`) and save
the list of used packages and their versions (`uv.lock`).

## Data

Dataset: Day 1 training split of the Kaggle competition
[OFC 2027 ML Challenge – Fibre-Optic Vehicle Detection](https://www.kaggle.com/competitions/ofc-2027-ml-challenge-fibre-optic-vehicle-detection),
recorded on 13 November 2026. The data is used here for educational purposes only; all rights
belong to the competition organisers.

The competition has three instruments on three co-located fibres (DAS, PM1000 polarimeter,
coherent receiver) and three tasks. This project solves only **Task 1 - vehicle detection with
DAS**, because DAS data are images (fibre location × time) and fit a convolutional network well,
and because one well-packaged model is enough for this assignment.

The training split has about 74 MB:

- 17 DAS chunks (about 17 minutes of recording), 2 PNG images and 1 JSON file in each;
- `query_index.csv` - 840 query seconds;
- `train_query_labels.csv` - the same seconds with the label `p_vehicle` (1 = a vehicle passed).

How the labels are defined (from the challenge description):

- labels come from a CCTV camera; the negative seconds were checked against CCTV that covers the
  whole monitored road and contain no vehicle;
- a vehicle passage produces a sensing response that lasts **30-60 seconds**, but each event is
  marked by **one reference second**. The positive label marks this reference, not every second
  of the response.

This explains what the EDA shows ([`notebooks/eda.ipynb`](notebooks/eda.ipynb)): a vehicle is visible on the fibre
for many seconds before and after its label, so the model has to recognise the right moment of
an event, not just the presence of vibration.

Possible challenges:

- strong class imbalance: only 5% of seconds have a vehicle;
- very few positive examples (42 in total, 6 in validation), so the validation metrics are noisy;
- gaps and invalid pixels in the recording;
- the sensor and video clocks may be slightly shifted;
- one event = one labelled second inside a 30-60 s response, so seconds right before and after a
  label look like a vehicle but are labelled 0.

## Modeling

### Preprocessing

1. The PNG images are decoded to radians with the formulas from the dataset documentation.
2. Three feature maps are built: the logarithm of the phase RMS, the absolute phase step between
   neighbouring time bins (wrapped to [0, π]) and the share of valid pixels.
3. Only the fibre section **480-740 m** is kept: the EDA shows that vehicles are visible only
   there (see [`notebooks/eda.ipynb`](notebooks/eda.ipynb), section 7). Neighbouring fibre locations are averaged in
   groups of 8 (383 → 47 locations, about 5.4 m each). Both settings are in
   `configs/preprocess/das.yaml`.
4. All chunks are joined into one timeline and cached in `data/processed/train.npz`.
5. For each query the last 8 seconds (160 time bins) are cut out: one input is a tensor
   `[3, 47, 160]`.

### Model

A small convolutional network (PyTorch Lightning): three blocks Conv → BatchNorm → ReLU →
MaxPool (16, 32, 64 channels), global average pooling, dropout and a linear layer with one output.
The feature normalisation is stored inside the model, so the same raw tensor goes into PyTorch,
ONNX, TensorRT and Triton.

Training details:

- loss - binary cross-entropy with a positive class weight (number of negatives / number of
  positives ≈ 19);
- optimiser - AdamW, learning rate 0.001;
- augmentation - random shift of the window back in time (up to 250 ms) and Gaussian noise;
- up to 60 epochs, early stopping after 20 epochs without improvement, checkpoint selection by
  validation AP.

### Baseline

As a simple reference I checked one hand-made feature: the mean signal energy in one stretch of
the fibre during the last 1-4 seconds. The best stretch gives AP ≈ 0.22 on the training seconds.

### Current results (validation part, 168 seconds)

| Model                                       | AP       | ROC AUC  | F1 (threshold 0.5) |
| ------------------------------------------- | -------- | -------- | ------------------ |
| Random                                      | 0.04     | 0.50     | -                  |
| CNN, whole fibre 250-1000 m (first version) | 0.30     | 0.88     | 0.13               |
| **CNN, fibre section 480-740 m**            | **0.47** | **0.92** | 0.14               |

The current model (last row) is the best epoch (15 of 36) of the training run on an NVIDIA RTX
3060 Ti with seed 42; the training loss goes down from 1.29 to 0.60. The validation part has
only 6 vehicle seconds, so AP changes a lot between epochs, seeds and devices: on CPU the same
setup gave AP 0.36 (seed 42) and 0.24 (seed 1). The numbers should be read with care. Cropping
the fibre made training more stable: on the whole fibre one run stopped early with AP about 0.2.
The training plots are in the [`plots`](plots) folder.

## Deployment

The model is used as a Python package with a command line interface: the `infer` command reads a
folder with DAS data and writes a CSV file with probabilities (format above). For serving, the
model is exported to ONNX and TensorRT and can be run in Triton Inference Server.

---

# Technical part

## Project structure

```
fibre-vehicle-detection/
├── configs/                    # Hydra configs (one folder per group)
│   ├── config.yaml             # main entry point with defaults
│   ├── data/                   # paths, column names, DVC remote, public archive URL
│   ├── preprocess/             # pooling factor, window length, time bin size
│   ├── model/                  # CNN channels, kernel size, dropout
│   ├── train/                  # split, batch size, epochs, optimiser, augmentation
│   ├── logging/                # MLflow address and experiment name
│   ├── export/                 # ONNX, TensorRT and Triton settings
│   └── infer/                  # input folder and output file
├── data/raw.dvc                # DVC pointer to the raw training split
├── notebooks/eda.ipynb         # exploratory data analysis (DAS theory, signal, labels)
├── plots/                      # training plots (loss, AP, ROC AUC, F1)
├── fibre_vehicle_detection/    # Python package
│   ├── commands.py             # single CLI entry point (Fire + Hydra Compose API)
│   ├── constants.py, paths.py  # constants and project paths
│   ├── data/
│   │   ├── download.py         # DVC pull, download_data()
│   │   ├── das_reader.py       # PNG decoding and feature maps
│   │   ├── windows.py          # cutting windows that end at the query time
│   │   └── datamodule.py       # Dataset and LightningDataModule
│   ├── models/                 # CNN and LightningModule
│   ├── training/               # training pipeline and plots
│   ├── inference/              # batch inference
│   └── export/                 # ONNX, TensorRT, Triton
├── pyproject.toml              # dependencies and tool settings (uv)
└── uv.lock                     # exact versions of all packages
```

## Setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (Python 3.11-3.13 is
   used; uv can install it for you). An NVIDIA GPU is optional for training and needed for
   TensorRT. Docker is needed for Triton.

2. Clone the repository and install the dependencies:

   ```bash
   git clone https://github.com/sapfira13/fibre-vehicle-detection.git
   cd fibre-vehicle-detection
   uv sync
   ```

   `uv sync` creates the virtual environment `.venv` and installs the exact versions from
   `uv.lock`. On Windows and Linux PyTorch is installed with CUDA 12.8 support.

3. Install the git hooks and check the code:

   ```bash
   uv run pre-commit install
   uv run pre-commit run -a
   ```

4. Start the MLflow server (in a separate terminal). The address is set in
   `configs/logging/mlflow.yaml`:

   ```bash
   uv run mlflow server --host 127.0.0.1 --port 8080
   ```

## Data

The data is stored with [DVC](https://dvc.org/) on **Yandex Disk** (through WebDAV). There are
two DVC remotes in `.dvc/config`:

- `data_storage` - `webdavs://webdav.yandex.ru/fibre-vehicle-detection/dvc/data` (the raw
  training split);
- `models_storage` - `webdavs://webdav.yandex.ru/fibre-vehicle-detection/dvc/models` (trained
  models).

WebDAV needs a login and a password, so `dvc pull` works only for the owner of the disk. For
everybody else the training split is also published as a public archive (`das_train.zip` in the
GitHub release `data-v1`), and `download_data()` downloads it from there (the link is
`data.public_url` in `configs/data/das.yaml`).

You do not need to download the data by hand: `train` and `infer` call it automatically. The
logic is:

1. if the files are already in `data/raw/train`, use them;
2. otherwise run `dvc pull` from the `data_storage` remote (DVC Python API);
3. if DVC does not work, call `download_data()`.

You can also run it by hand:

```bash
uv run python -m fibre_vehicle_detection.commands download_data
```

For the owner, to save new data or models. Create an app password in Yandex ID (type "Files",
WebDAV), then save the login and the password **locally** (they go to `.dvc/config.local`, which
is not committed to Git):

```bash
uv run dvc remote modify --local data_storage user <yandex-login>
uv run dvc remote modify --local data_storage password <app-password>
uv run dvc remote modify --local models_storage user <yandex-login>
uv run dvc remote modify --local models_storage password <app-password>

uv run dvc add data/raw
uv run dvc push -r data_storage -j 1 data/raw.dvc
uv run dvc add models/das_detector.ckpt models/das_detector.onnx models/das_detector.plan
uv run dvc push -r models_storage -j 1 models/das_detector.ckpt.dvc models/das_detector.onnx.dvc models/das_detector.plan.dvc
```

`-j 1` uploads one file at a time. Without it DVC sends many files in parallel, and Yandex
Disk answers `429 Too Many Requests`. If this happens anyway, wait a minute and run the same
command again: files that are already uploaded are skipped. The remote folders
(`fibre-vehicle-detection/dvc/data` and `.../models`) must exist on the disk before the first
push; DVC does not create them on Yandex Disk.

To check that the remote has everything:

```bash
uv run dvc status -c -r data_storage data/raw.dvc
uv run dvc status -c -r models_storage models/das_detector.ckpt.dvc models/das_detector.onnx.dvc models/das_detector.plan.dvc
```

## Train

All commands use one entry point: `python -m fibre_vehicle_detection.commands` (the file
`fibre_vehicle_detection/commands.py`). Every argument after the command name is a Hydra
override.

Preprocess the data (optional, `train` does it automatically):

```bash
uv run python -m fibre_vehicle_detection.commands preprocess
```

Train the model:

```bash
uv run python -m fibre_vehicle_detection.commands train
```

Change hyperparameters from the command line:

```bash
uv run python -m fibre_vehicle_detection.commands train train.max_epochs=50 train.learning_rate=0.0005
uv run python -m fibre_vehicle_detection.commands train preprocess.window_seconds=4 model.dropout=0.5
```

What happens during training:

1. the data is loaded (DVC or the public archive) and the DAS images are decoded into feature maps;
2. the queries are split by time into train (80%) and validation (20%);
3. the normalisation statistics are computed **only on the train part**;
4. the CNN is trained; the validation part is used for early stopping and for choosing the best
   checkpoint (by AP);
5. `train_loss`, `val_loss`, `val_ap`, `val_auroc`, `val_f1`, all hyperparameters and the git
   commit id are logged to MLflow;
6. plots are saved to `plots/` (and to MLflow), the best model is saved to
   `models/das_detector.ckpt`.

## Infer

```bash
uv run python -m fibre_vehicle_detection.commands infer
uv run python -m fibre_vehicle_detection.commands infer infer.data_dir=path/to/split \
    infer.output_path=predictions/new_predictions.csv
```

`infer.data_dir` is any folder in the format described above (`DAS/` and `query_index.csv`). By
default it is the training split. If the model is not in `models/`, it is pulled with DVC from
`models_storage`. If the folder also has `train_query_labels.csv`, the AP is printed.

To run the model as a service, use Triton Inference Server: the steps are in
[Triton Inference Server](#triton-inference-server) below.

## Production packaging

### ONNX

```bash
uv run python -m fibre_vehicle_detection.commands export_onnx
```

The model is saved to `models/das_detector.onnx`. Input `das_window`: float32
`[batch, 3, 47, 160]` (raw features, the normalisation is inside the model). Output
`probability`: float32 `[batch, 1]`.

### TensorRT

Needs an NVIDIA GPU:

```bash
uv sync --extra tensorrt
uv run python -m fibre_vehicle_detection.commands export_tensorrt
```

The engine is saved to `models/das_detector.plan` with a dynamic batch from 1 to 32. With
TensorRT 10 it is built in FP16 (`export.tensorrt_fp16`); TensorRT 11 builds only strongly typed
networks, so there the engine keeps the FP32 precision of the ONNX model. Settings are in
`configs/export/default.yaml`.

### Triton Inference Server

1. Put the ONNX model into a Triton model repository. Its `config.pbtxt` is generated from the
   Hydra config:

   ```bash
   uv run python -m fibre_vehicle_detection.commands export_onnx
   uv run python -m fibre_vehicle_detection.commands prepare_triton
   ```

2. Start Triton in Docker (remove `--gpus all` to run on CPU):

   ```bash
   docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \
     -v "$(pwd)/serving/model_repository:/models" \
     nvcr.io/nvidia/tritonserver:25.01-py3 tritonserver --model-repository=/models
   ```

   In Windows PowerShell use `-v "${PWD}/serving/model_repository:/models"` and write the command
   in one line.

3. Send requests. This command sends a few windows over HTTP and compares the answers with
   PyTorch:

   ```bash
   uv run python -m fibre_vehicle_detection.commands triton_infer
   ```
