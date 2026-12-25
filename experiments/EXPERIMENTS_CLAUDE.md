# OFC 2027: Claude's experiments (25 Dec 2026)

All numbers are also in MLflow: run `uv run python experiments/log_claude_experiments.py`
with the MLflow server on `127.0.0.1:8080` (see the script's docstring). It creates the
experiments below and the registered models with versions and descriptions. The raw data
for the script is `experiments/claude_experiments.json`, the cycle model parameters are in
`experiments/cycle_models.json`.

Score = (AP_DAS + (AP_PM1000 + AP_Coherent) / 2 + AP_Fusion) / 3. Every test split scores
only 180 seconds (about 9 vehicles), so public differences below about 0.02 are noise.

## Kaggle submissions (MLflow experiment `ofc-kaggle-submissions`)

| File                             |      Public | What changed                                                    |
| -------------------------------- | ----------: | --------------------------------------------------------------- |
| submission.csv                   |       0.121 | Our four CNNs (DAS on GPU, PM1000, coherent, fusion)            |
| submission_cycle_prior.csv       |       0.223 | Optical columns = traffic-cycle kernel, bandwidth 5 s           |
| submission_das_x_cycle.csv       |       0.228 | Also p_das = sqrt(DAS CNN x cycle)                              |
| submission_cycle_wide.csv        |       0.256 | Kernel bandwidth 8 s                                            |
| submission_harmonic_clock.csv    |        0.20 | Harmonic (sin/cos) cycle everywhere, DAS + 0.5 x cycle          |
| V2-V9 (user log, EXPERIMENTS.md) | 0.287-0.298 | Logistic-regression DAS (cycle_das.py), optical from cycle_wide |
| submission_v10_growing_cycle.csv |      0.2956 | V9 DAS; cycle width grows with distance from train              |

Recommended final pair: V9 (best public) and V10 (same DAS, cycle model that accounts for
the period uncertainty, aimed at the private part).

## Registered models (MLflow experiment `ofc-model-registry`)

| Model                                                           | Versions                                                             | Description                                                               |
| --------------------------------------------------------------- | -------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| traffic_cycle_kernel                                            | v1 bw 5 s, v2 bw 8 s (alias champion), v3 growing (alias challenger) | Time-only prior from the ~96 s traffic-light cycle, input `query_time_us` |
| traffic_cycle_harmonic                                          | v1                                                                   | Logistic regression on cycle phase harmonics                              |
| das_detector_cnn                                                | v1                                                                   | Task 1 CNN (ONNX); needs `models/das_detector.onnx` (dvc pull)            |
| pm1000_detector_cnn, coherent_detector_cnn, fusion_detector_cnn | v1                                                                   | Tasks 2-3 CNNs (ONNX), chance level                                       |

The registered cycle models reproduce the optical columns of the submissions exactly
(difference below 1e-6).

## Optical findings (Tasks 2-3, experiments `ofc-optical-eda`, `ofc-optical-validation`)

- No vehicle signal in PM1000 or coherent data: EDA, seed sweep and a label-shift control
  (the CNNs reach the same AP with labels shifted by +-60-120 s).
- The coherent capture schedule correlates with vehicle clusters, so schedule features are
  excluded.
- Traffic cycle: 96.1 +- 1.07 s (bootstrap over 11 platoons). Vehicles pass in a window of
  about 33-70 s of the phase. The phase error grows with every cycle: public is 6-13 cycles
  from the training centre, private 14-18.
- Forward-in-time checks (fit on a prefix, score later seconds, random AP 0.057): harmonic
  cycle rolling 0.174 / fixed 0.229, kernel 0.146-0.163 / 0.063; adding optical features on
  top of the cycle makes it worse (0.11-0.15). Overlapping-signal check: optical activity
  does not grow with the number of vehicles (|r| <= 0.28, mixed sign).

## DAS findings (Task 1, experiment `ofc-das-validation`)

Folds: train on the first 336/504/672 s, validate on the next 168 s. V9 = 0.2654 / 0.3065 /
0.5977 (mean 0.390), reproduced exactly.

| Idea                                              |                 Mean AP | Result                           |
| ------------------------------------------------- | ----------------------: | -------------------------------- |
| V9 + cycle clock (weight 0.1-0.5)                 |             0.380-0.388 | worse                            |
| Causal sharpening (minus max of previous seconds) |             0.348-0.387 | worse                            |
| Rising-edge term                                  |             0.354-0.378 | worse                            |
| Row pooling 4 or 2 instead of 8, windows 1-4 s    | 0.31-0.35 single models | no gain; both channels needed    |
| Ensemble of 18 logistic models                    |             0.376-0.387 | worse                            |
| V9 + our CNN, rank 50/50                          |                   0.406 | unstable (+0.15 / -0.07 / -0.03) |

Forward check of our CNN: 1 seed 0.219, 2 seeds 0.236, 2 seeds + 0.5 x cycle 0.246.

## Ideas not tried yet

- Describe the platoon shape on the cycle phase explicitly (green window 33-70 s) instead
  of a sum of Gaussians around 42 points.
- Check the stability of the DAS result on groups of passages: the mean 0.39 rests mostly
  on the third fold (0.60 against 0.27-0.31).
