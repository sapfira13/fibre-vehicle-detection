# Fibre-optic vehicle detection

Author: Nina Sukhnat

## Problem Statement

Detect road vehicles that pass a railway bridge, using only the signals of optical fibres laid
along the road. Three kinds of optical measurement are used:

- **distributed acoustic sensing (DAS)**: an interrogator sends laser pulses into the fibre and
  measures how the optical phase changes at every point of it, so the fibre works as a long chain
  of vibration sensors;
- a **PM1000 polarimeter**: it measures the state of polarisation (Stokes vector) of the light
  at the end of a fibre about 50 times per second;
- a **coherent receiver**: it receives a real 33 GBaud telecom data signal and its DSP estimates
  the polarisation of the signal about once every 1-2 seconds.

A passing vehicle shakes the ground; this changes the optical phase near the vehicle (seen by
DAS) and may change the polarisation of the whole link (seen by the polarimeter and the coherent
receiver).

For every second of a recording a model answers: **did a road vehicle pass during this
second?** Such a detector can turn existing telecom fibres into a cheap traffic counter that
works in any light and weather and does not film people.

This is a supervised binary classification problem on signal data: 2D for DAS (fibre location ×
time) and multichannel time series for the polarisation instruments.

### Context: the OFC 2027 ML Challenge

The task and the data come from the
[OFC 2027 ML Challenge – Fibre-Optic Vehicle Detection](https://ofc-ml-challenge.github.io/ofc-2027-ml-challenge/),
run by the University of Bristol (Smart Internet Lab) for the OFC 2027 conference. Several
co-located optical fibres follow the same road route in Bristol, UK, near a railway bridge, and
are read by different instruments. The challenge has three tasks on the same labelled seconds,
and this project solves all three:

| Task | Prediction column           | Sensor input                                | Score                     |
| ---- | --------------------------- | ------------------------------------------- | ------------------------- |
| 1    | `p_das`                     | DAS                                         | AP                        |
| 2    | `p_pm1000` and `p_coherent` | PM1000 **or** coherent receiver, each alone | mean AP of the two models |
| 3    | `p_fusion`                  | PM1000 **and** coherent receiver together   | AP                        |

The combined score is `(AP_DAS + (AP_PM1000 + AP_Coherent) / 2 + AP_Fusion) / 3`.

The official rules that matter for this project:

- for every query, only sensor data available **at or before the query time** may be used, with at
  most **120 seconds of history**;
- video and reference labels may not be used at inference;
- every query must get a probability, even when the sensor data are missing or invalid;
- the test set has 1,110 query seconds (673 public, 437 private), 180 of them are scored in each
  period; the organisers also plan a final check on recordings from unseen dates.

Important dates of the challenge: data release on 2 December 2026, submission deadline on
30 January 2027, finalists on 15 February 2027, winners at OFC 2027 (7-11 March 2027).

In this project all three tasks share one pipeline: the same windowing, CNN, training,
logging, export and serving code; the task is chosen with one Hydra option
(`preprocess=das|pm1000|coherent|fusion`).

## Input and Output Data Format

The models take a folder in the competition format:

- `DAS/UTC_*/` (Task 1) - one folder per recording chunk (about 60 s). Each chunk has two 16-bit
  grayscale PNG images - mean optical phase and phase fluctuation RMS - and `metadata.json` with
  the time edges of every column and the constants to decode pixels. Rows are fibre locations
  (1,102), columns are time bins of 50 ms. Pixel value `0` marks invalid data.
- `PM1000/RUN_*/C*/PM1000_*.csv` (Tasks 2 and 3) - polarimeter samples: time stamp, normalised
  Stokes components `S1, S2, S3`, degree of polarisation `DOP`, optical power and validity flags.
- `Coherent receiver/stokes.csv` (Tasks 2 and 3) - one row per captured waveform: capture time
  bounds, Stokes vectors of the two polarisation tributaries (`p0_*`, `p1_*`), EVM,
  constellation spread and a quality status.
- `query_index.csv` - the seconds to predict, with the columns `query_id` and `query_time_us`
  (Unix time in microseconds).

For every query a model uses **only the data recorded at or before the query time** (a window
of the last 8 s for DAS and 16 s for the polarisation data), as the competition rules require.

Each model saves predictions as a UTF-8 CSV file with a header row and commas as separators. Each
query has one output row with 2 columns:

- `query_id` - the query identifier from `query_index.csv`;
- the probability (from 0 to 1) that a vehicle passed during this second, in the column of the
  task: `p_das`, `p_pm1000`, `p_coherent` or `p_fusion` (the names of the competition
  submission).

Queries with missing or invalid sensor data still get a prediction: missing values are filled with
the training mean.

## Metrics

The main metric is **Average Precision (AP)**, the same metric as in the competition (for Task
2, the mean AP of the PM1000 and coherent models). It fits a task with strong class imbalance
better than accuracy: a model that always says "no vehicle" has 95% accuracy but AP ≈ 0.05.

Additional metrics:

- ROC AUC;
- F1 score at the threshold 0.5.

My initial target was AP ≥ 0.3 on the validation part (6 times better than random) for
Task 1. For Tasks 2 and 3 the target was set after the EDA: to find out honestly whether the
polarisation data carry any vehicle signal at all, and to report a result that is not luck.

## Validation

Only the training split has labels: 840 consecutive seconds, 42 of them with a vehicle. The labels
of the public and private test sets are hidden by the organisers.

Neighbouring seconds look almost the same, so a random split would leak information. I use a
**chronological split**: the first 80% of seconds (672) for training and the last 20% (168, with
6 vehicle seconds) for validation. The normalisation statistics are computed only on the training
part. All four tasks use the same split.

Because the validation part has only 6 vehicle seconds, one run can be lucky. For Tasks 2 and 3
I therefore train each model with 5 seeds and add a **label-shift control**: the labels are
shifted in time by ±60 s and ±120 s (so they are wrong), and the model is trained again. A model
that really sees vehicles must be clearly better with the true labels than with the shifted
ones.

To ensure reproducibility, I use a fixed random seed (`seed` in `configs/config.yaml`) and save
the list of used packages and their versions (`uv.lock`).

## Data

Dataset: Day 1 training split of the Kaggle competition
[OFC 2027 ML Challenge – Fibre-Optic Vehicle Detection](https://www.kaggle.com/competitions/ofc-2027-ml-challenge-fibre-optic-vehicle-detection),
recorded on 13 November 2026. The data is used here for educational purposes only; all rights
belong to the competition organisers.

The training split has about 84 MB:

- 17 DAS chunks (about 17 minutes of recording, 74 MB), 2 PNG images and 1 JSON file in each;
- 4 PM1000 files (41,339 samples, about 16 minutes at ~49 samples/s, 9 MB);
- the coherent receiver table (460 captures, 0.4 MB);
- `query_index.csv` - 840 query seconds;
- `train_query_labels.csv` - the same seconds with the label `p_vehicle` (1 = a vehicle passed).

So it is a small labelled dataset: 840 labelled seconds with 42 vehicle seconds (5%), 6 of them
in the validation part. The same labels are used for all tasks.

The optional unlabelled Day 2 recordings (19 November, about 2 GB) allowed for Tasks 2 and 3
are **not used**: the EDA shows no vehicle signal in the Day 1 polarisation data, so
self-supervised pre-training on more data of the same kind is not likely to help (see
[`notebooks/eda_optical.ipynb`](notebooks/eda_optical.ipynb), section 10).

How the labels are defined (from the challenge description):

- labels come from a CCTV camera; the negative seconds were checked against CCTV that covers the
  whole monitored road and contain no vehicle;
- a vehicle passage produces a sensing response that lasts **30-60 seconds**, but each event is
  marked by **one reference second**. The positive label marks this reference, not every second
  of the response.

This explains what the DAS EDA shows ([`notebooks/eda.ipynb`](notebooks/eda.ipynb)): a vehicle is visible on the fibre
for many seconds before and after its label, so the model has to recognise the right moment of
an event, not just the presence of vibration.

The polarisation EDA ([`notebooks/eda_optical.ipynb`](notebooks/eda_optical.ipynb)) explains the physics of polarisation sensing
and shows the main finding for Tasks 2 and 3: the polarisation of this link is extremely stable
(it stays within 0.4° on the Poincaré sphere for 16 minutes), and **no vehicle signature is
found**: event-triggered averages, simple features over different windows and lags, and the
correlation with the DAS vibration energy are all at chance level. It also shows that the
coherent receiver changes its capture schedule during the recording, and that this schedule
correlates with the vehicle clusters, so features that depend on it are not used.

Possible challenges:

- strong class imbalance: only 5% of seconds have a vehicle;
- very few positive examples (42 in total, 6 in validation), so the validation metrics are noisy;
- gaps and invalid pixels in the recording;
- the sensor and video clocks may be slightly shifted;
- one event = one labelled second inside a 30-60 s response, so seconds right before and after a
  label look like a vehicle but are labelled 0;
- for Tasks 2 and 3: the polarisation signal is weak or absent, the coherent receiver gives only
  about one capture per 2 s with gaps up to 6 s.

## Modeling

### Preprocessing

Every sensor is turned into the same kind of input: a feature timeline `[channel, row, time]` on a
uniform time grid, where a column uses only observations recorded at or before its right edge.
For each query the window that ends at the query time is cut out.

**DAS (Task 1):**

1. The PNG images are decoded to radians with the formulas from the dataset documentation.
2. Three feature maps are built: the logarithm of the phase RMS, the absolute phase step between
   neighbouring time bins (wrapped to [0, π]) and the share of valid pixels.
3. Only the fibre section **480-740 m** is kept: the EDA shows that vehicles are visible only
   there (see [`notebooks/eda.ipynb`](notebooks/eda.ipynb), section 7). Neighbouring fibre locations are averaged in
   groups of 8 (383 → 47 locations, about 5.4 m each). Both settings are in
   `configs/preprocess/das.yaml`.
4. All chunks are joined into one timeline and cached in `data/processed/train_das.npz`.
5. For each query the last 8 seconds (160 time bins) are cut out: one input is a tensor
   `[3, 47, 160]`.

**PM1000 (Task 2):** 200 ms columns, 9 channels: the mean Stokes vector of the column with the
mean of the last 10 s subtracted (a causal high-pass that removes the slow drift), the angle
between consecutive columns (SOP speed), the angular jitter inside the column, high-passed
power, power standard deviation, DOP and the number of samples. Input `[9, 1, 80]` (16 s).

**Coherent receiver (Task 2):** the latest capture is held until the next one (at most 6 s), 12
channels: high-passed Stokes vectors of both tributaries, the angle to the previous capture,
EVM and constellation spread of both. The capture age is not a feature on purpose (see the EDA).
Input `[12, 1, 80]`.

**Fusion (Task 3):** both sets stacked on the common grid, input `[21, 1, 80]` (early fusion).

All settings are in `configs/preprocess/<sensor>.yaml`, the code is in
`fibre_vehicle_detection/data/das_reader.py` and `optical_reader.py`.

### Model

A small convolutional network (PyTorch Lightning): three blocks Conv → BatchNorm → ReLU →
MaxPool (16, 32, 64 channels), global average pooling, dropout and a linear layer with one output.
The same class serves all tasks: for DAS it is a 2D CNN over fibre location × time (about 25 K
parameters); for the polarisation data there is one row, so the kernels and pooling act only
along time and it works as a 1D CNN (8-10 K parameters).
The feature normalisation is stored inside the model, so the same raw tensor goes into PyTorch,
ONNX, TensorRT and Triton.

Training details:

- loss - binary cross-entropy with a positive class weight (number of negatives / number of
  positives ≈ 19);
- optimiser - AdamW, learning rate 0.001;
- augmentation - random shift of the window back in time (up to 5 columns: 250 ms for DAS,
  1 s for the polarisation data) and Gaussian noise;
- up to 60 epochs, early stopping after 20 epochs without improvement, checkpoint selection by
  validation AP.

### Baseline

As a simple reference I checked one hand-made feature: the mean signal energy in one stretch of
the fibre during the last 1-4 seconds. The best stretch gives AP ≈ 0.22 on the training seconds.

### Results (validation part, 168 seconds, 6 vehicle seconds)

Random guessing gives AP ≈ 0.04 (6 / 168) and ROC AUC 0.5.

**Task 1 - DAS:**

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

**Tasks 2 and 3 - polarisation (CPU runs):**

| Model                      | AP, seed 42 | AP, 5 seeds          | AP with shifted labels, 12 runs |
| -------------------------- | ----------- | -------------------- | ------------------------------- |
| Random                     | 0.04        | -                    | 0.02-0.06                       |
| PM1000 (Task 2)            | 0.22        | 0.07-0.26, mean 0.16 | 0.04-0.32, mean 0.13            |
| Coherent receiver (Task 2) | 0.03        | 0.03-0.04, mean 0.03 | 0.06-0.37, mean 0.13            |
| Fusion (Task 3)            | 0.03        | 0.03-0.05, mean 0.04 | 0.06-0.29, mean 0.15            |

ROC AUC of the seed-42 models: 0.65 (PM1000), 0.32 (coherent), 0.43 (fusion).

How to read this:

- With shifted labels the validation part has 4-10 vehicle seconds instead of 6, so random AP is
  0.02-0.06 there.
- The coherent and fusion models are at chance level, as the EDA predicted. With wrong labels
  they even score higher, which shows how much the validation AP depends on where the clusters
  of positive seconds fall.
- The PM1000 model looks better than random (AP 0.07-0.26), but it reaches **about the same AP
  when the labels are shifted by one or two minutes**, i.e. when they are wrong. So it does not
  detect vehicles: the 6 validation vehicle seconds form one cluster (869-897 s), and a model
  that happens to give higher scores to that half minute (for example, because of the slow
  polarisation drift) gets a high validation AP. The validation AP is also the best of up to 60
  epochs, which adds optimism.
- Task 2 score on validation: (0.22 + 0.03) / 2 ≈ 0.13 for seed 42, but in practice chance level.
- Fusion is not better than its inputs: if neither stream carries the signal, combining them
  cannot help.

The conclusion for this recording: **only DAS detects the vehicles**. The polarisation models are
kept because they complete the pipeline for all competition columns, and the same code would
work if the polarisation data of other days carry a signal.

The training plots of every task are in [`plots/<task>`](plots).

### Results on the Kaggle test

The test splits (public and private, 1,110 queries) have hidden labels. The leaderboard scores
only 180 seconds in each split (about 9 vehicle seconds), so differences below about 0.02 are
noise, and repeated selection on the public score overfits it.

The competition hosts allow a **traffic-cycle prior**: a model of the absolute query time,
trained on the Day 1 labels and frozen, may be used in all four columns. The Day 1 labels show
that vehicles pass in platoons every **96.1 ± 1.1 s** (traffic lights; vehicles come in a window
of about 33-70 s of the cycle phase). This time-only model is much better than the polarisation
models, which are at chance level, so it is used in the three optical columns.

| Submission                       | Public    | p_das                                    | Optical columns                    |
| -------------------------------- | --------- | ---------------------------------------- | ---------------------------------- |
| submission.csv                   | 0.121     | DAS CNN                                  | PM1000, coherent and fusion CNNs   |
| submission_cycle_prior.csv       | 0.223     | DAS CNN                                  | cycle prior, kernel 5 s            |
| submission_cycle_wide.csv        | 0.256     | DAS CNN                                  | cycle prior, kernel 8 s            |
| submission_harmonic_clock.csv    | 0.200     | DAS CNN + 0.5 × cycle                    | cycle prior, sin/cos harmonics     |
| submission_v4_das.csv            | 0.290     | logistic regression on DAS features      | cycle prior, kernel 8 s            |
| **submission_v9_das.csv**        | **0.298** | 75% V4 + 25% model on the 630-740 m rows | cycle prior, kernel 8 s            |
| submission_v10_growing_cycle.csv | 0.296     | as V9                                    | cycle prior, width grows with time |

The final pair is V9 (best public) and V10. V10 takes into account that the cycle period is
known only to about ±1.1 s, so the phase error grows with every cycle: the prior is 7.6-14 s wide
on the public part and 15-20 s on the private part. All experiments, with their parameters and
results, are logged in MLflow (see [Experiments and model registry](#experiments-and-model-registry)).

## Deployment

The models are used as a Python package with a command line interface: the `infer` command reads
a folder with recordings and writes a CSV file with probabilities (format above), one model per
task. For serving, each model is exported to ONNX and TensorRT, and all of them can be served by
one Triton Inference Server.

---

# Technical part

## Project structure

```
fibre-vehicle-detection/
├── configs/                    # Hydra configs (one folder per group)
│   ├── config.yaml             # main entry point with defaults
│   ├── data/                   # paths, column names, DVC remote, public archive URLs
│   ├── preprocess/             # one file per task: das, pm1000, coherent, fusion
│   ├── model/                  # CNN channels, kernel size, dropout
│   ├── train/                  # split, batch size, epochs, optimiser, augmentation
│   ├── logging/                # MLflow address and experiment name
│   ├── export/                 # ONNX, TensorRT and Triton settings
│   └── infer/                  # input folder and output file
├── data/raw.dvc                # DVC pointer to the raw training split
├── notebooks/
│   ├── eda.ipynb               # EDA for Task 1 (DAS theory, signal, labels)
│   └── eda_optical.ipynb       # EDA for Tasks 2-3 (polarisation theory, PM1000, coherent)
├── plots/<task>/               # training plots (loss, AP, ROC AUC, F1) of each task
├── experiments/                # Kaggle test experiments: MLflow logging script and summary
├── predictions/                # Kaggle submission files
├── EXPERIMENTS.md              # log of the V1-V9 submissions
├── fibre_vehicle_detection/    # Python package
│   ├── commands.py             # single CLI entry point (Fire + Hydra Compose API)
│   ├── cycle_das.py            # logistic-regression DAS model of the V4-V9 submissions
│   ├── constants.py, paths.py  # constants and project paths
│   ├── data/
│   │   ├── download.py         # DVC pull, download_data()
│   │   ├── das_reader.py       # DAS: PNG decoding and feature maps
│   │   ├── optical_reader.py   # PM1000 and coherent receiver feature timelines
│   │   ├── features.py         # chooses the reader for the task, caches features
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
everybody else the training split is also published as two public archives in the GitHub
release `data-v1`: `das_train.zip` (DAS and labels) and `optical_train.zip` (PM1000 and coherent
receiver), and `download_data()` downloads them from there (the links are `data.public_urls` in
`configs/data/competition.yaml`).

You do not need to download the data by hand: `train` and `infer` call it automatically. The
logic is:

1. if the files the task needs are already in `data/raw/train`, use them;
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

The same for the other tasks: replace `das` with `pm1000`, `coherent` or `fusion` in the model
file names.

`-j 1` uploads one file at a time. Without it DVC sends many files in parallel, and Yandex
Disk answers `429 Too Many Requests`. If this happens anyway, wait a minute and run the same
command again: files that are already uploaded are skipped. The remote folders
(`fibre-vehicle-detection/dvc/data` and `.../models`) must exist on the disk before the first
push; DVC does not create them on Yandex Disk.

To check that the remote has everything:

```bash
uv run dvc status -c -r data_storage data/raw.dvc
uv run dvc status -c -r models_storage
```

## Train

All commands use one entry point: `python -m fibre_vehicle_detection.commands` (the file
`fibre_vehicle_detection/commands.py`). Every argument after the command name is a Hydra
override.

**The task is chosen with `preprocess=...`**: `das` (Task 1, the default), `pm1000` or
`coherent` (Task 2), `fusion` (Task 3). It selects the sensor files, the features and the names
of everything the task produces: `models/<task>_detector.*`, `plots/<task>/`, the MLflow
experiment `<task>-vehicle-detection`, `predictions/<task>_predictions.csv` with the column
`p_<task>`, and the Triton model `<task>_detector`. Every command below works for every task.

Preprocess the data (optional, `train` does it automatically):

```bash
uv run python -m fibre_vehicle_detection.commands preprocess
```

Train the models:

```bash
uv run python -m fibre_vehicle_detection.commands train                      # Task 1, DAS
uv run python -m fibre_vehicle_detection.commands train preprocess=pm1000    # Task 2
uv run python -m fibre_vehicle_detection.commands train preprocess=coherent  # Task 2
uv run python -m fibre_vehicle_detection.commands train preprocess=fusion    # Task 3
```

Change hyperparameters from the command line:

```bash
uv run python -m fibre_vehicle_detection.commands train train.max_epochs=50 train.learning_rate=0.0005
uv run python -m fibre_vehicle_detection.commands train preprocess.window_seconds=4 model.dropout=0.5
```

What happens during training:

1. the data is loaded (DVC or the public archives) and turned into the feature timeline of the
   task;
2. the queries are split by time into train (80%) and validation (20%);
3. the normalisation statistics are computed **only on the train part**;
4. the CNN is trained; the validation part is used for early stopping and for choosing the best
   checkpoint (by AP);
5. `train_loss`, `val_loss`, `val_ap`, `val_auroc`, `val_f1`, all hyperparameters and the git
   commit id are logged to MLflow;
6. plots are saved to `plots/<task>/` (and to MLflow), the best model is saved to
   `models/<task>_detector.ckpt`.

## Infer

```bash
uv run python -m fibre_vehicle_detection.commands infer
uv run python -m fibre_vehicle_detection.commands infer preprocess=fusion
uv run python -m fibre_vehicle_detection.commands infer infer.data_dir=path/to/split \
    infer.output_path=predictions/new_predictions.csv
```

`infer.data_dir` is any folder in the format described above (the sensor folders of the task and
`query_index.csv`). By default it is the training split. If the model is not in `models/`, it is pulled with DVC from
`models_storage`. If the folder also has `train_query_labels.csv`, the AP is printed.

To run the model as a service, use Triton Inference Server: the steps are in
[Triton Inference Server](#triton-inference-server) below.

## Experiments and model registry

The experiments on the Kaggle test (validation of all ideas, every submission with its public
score, and the final models) are logged in MLflow by one script. Start the MLflow server
(see [Setup](#setup)) and run:

```bash
uv run python experiments/log_claude_experiments.py
```

The script reads `experiments/claude_experiments.json` (results) and
`experiments/cycle_models.json` (parameters of the traffic-cycle models). Running it again does
not duplicate anything. It creates these MLflow experiments:

- `ofc-optical-eda` - findings of the polarisation EDA, with the notebook;
- `ofc-optical-validation` - seed sweeps, label-shift controls, forward-in-time checks of the
  cycle priors and of the polarisation features;
- `ofc-das-validation` - DAS variants on three time folds (first 336/504/672 s for training,
  next 168 s for validation);
- `ofc-kaggle-submissions` - every submission with its public score, description and CSV file;
- `ofc-model-registry` - the runs from which the models are registered.

Registered models (MLflow Model Registry, each version has a description):

| Model                                                                 | Versions                                                                            |
| --------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| `traffic_cycle_kernel`                                                | v1 kernel 5 s, v2 kernel 8 s (alias `champion`, V9), v3 growing (`challenger`, V10) |
| `traffic_cycle_harmonic`                                              | v1 sin/cos harmonics of the cycle phase                                             |
| `das_detector_cnn`                                                    | v1 Task 1 CNN (ONNX; needs `models/das_detector.onnx`, run `dvc pull` first)        |
| `pm1000_detector_cnn`, `coherent_detector_cnn`, `fusion_detector_cnn` | v1 Tasks 2-3 CNNs (ONNX)                                                            |

A traffic-cycle model takes a table with the column `query_time_us` and returns probabilities:

```python
import mlflow
import pandas as pd

mlflow.set_tracking_uri("http://127.0.0.1:8080")
model = mlflow.pyfunc.load_model("models:/traffic_cycle_kernel@champion")
model.predict(pd.DataFrame({"query_time_us": [1794578173000000]}))
```

A readable summary of all experiments and findings is in
[`experiments/EXPERIMENTS_CLAUDE.md`](experiments/EXPERIMENTS_CLAUDE.md); the V1-V9 log is in
[`EXPERIMENTS.md`](EXPERIMENTS.md).

## Production packaging

### ONNX

```bash
uv run python -m fibre_vehicle_detection.commands export_onnx
```

The model is saved to `models/<task>_detector.onnx`. Input `<task>_window`, float32 (raw
features, the normalisation is inside the model): `[batch, 3, 47, 160]` for DAS,
`[batch, 9, 1, 80]` for PM1000, `[batch, 12, 1, 80]` for the coherent receiver and
`[batch, 21, 1, 80]` for fusion. Output `probability`: float32 `[batch, 1]`. Add
`preprocess=<task>` to export another task.

### TensorRT

Needs an NVIDIA GPU:

```bash
uv sync --extra tensorrt
uv run python -m fibre_vehicle_detection.commands export_tensorrt
```

The engine is saved to `models/<task>_detector.plan` with a dynamic batch from 1 to 32. With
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

   Repeat both commands with `preprocess=pm1000`, `preprocess=coherent` and
   `preprocess=fusion`: each task becomes one model (`<task>_detector`) in the same repository,
   and one Triton server serves all four.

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
   uv run python -m fibre_vehicle_detection.commands triton_infer preprocess=fusion
   ```
