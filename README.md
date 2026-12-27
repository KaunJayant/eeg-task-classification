# EEG task classification

How much does a model learn about a mental task, and how much does it rely on the person wearing the EEG headset? This project compares a convolutional network and a fully connected network on three participants from BCI Competition III Dataset V.

Each input contains 96 power spectral density features from eight channels and twelve frequency bins. The three labels represent imagined left-hand movement, imagined right-hand movement and word generation.

## Try a prediction

Use Python 3.10 in a fresh environment. The repository includes the session files, six trained checkpoints and the scaling parameters for each fold. Inference runs on CPU.

```sh
python -m pip install -r requirements.txt
python predict.py
python predict.py --model dnn --subject 2 --session 1 --row 113
python predict.py --verify
```

The first command after installation shows a real error. For participant 1, session 1, row 0, the CNN predicts right-hand movement. The recorded task is word generation. Use `--row` to inspect other examples. Sessions 1–3 have labels. Session 4 supports prediction only.

The [notebook](eeg_paper_replication.ipynb) compares the models with one confusion matrix per participant. Run it from the repository root with a Python kernel using the same environment.

## Accuracy on unseen participants

Each fold trains on two participants. Both the feature scaler and class weights are fitted on the training observations. The remaining participant contributes all evaluation rows for that fold. Each participant has equal weight in the mean.

| Model | Participant 1 | Participant 2 | Participant 3 | Mean accuracy | Mean macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training majority | 39.36% | 38.77% | 33.44% | 37.19% | 0.1805 |
| CNN | 40.06% | 38.00% | 37.43% | 38.50% | 0.3616 |
| DNN | 48.43% | 37.14% | 35.72% | 40.43% | 0.3901 |

The DNN gained 3.24 percentage points over the baseline on average. Most of that advantage came from participant 1. Both networks fell below the baseline on participant 2. The experiment covers 31,216 labeled rows from just three people, so the estimates have limited generalizability.

## How the evaluation changes the result

The original experiment standardizes each participant before pooling rows, then runs stratified three-fold cross-validation. This lets samples from the same person appear on both sides, and the evaluation rows influence normalization. The separate calibration run holds out a quarter of each participant’s labeled rows.

| Evaluation | CNN | DNN |
| --- | ---: | ---: |
| Hold out a whole participant | 38.50% | 40.43% |
| Split pooled rows | 69.14% | 63.65% |
| Train separately per participant | — | 77.95% |

Within-participant DNN scores were 86.51%, 77.69% and 69.63%. These are random row holdouts within the same labeled sessions. They measure performance after personal calibration, with nearby observations potentially shared across the split.

The uploaded manuscript and historical plots document the coursework. The table above reports mental-task classification. These data have no diagnostic labels.

## Reproduce training

- `python benchmark.py` trains the subject-held-out models and writes new checkpoints under `runs/`. Each checkpoint contains the model state, feature means and scales, architecture name, epoch count and held-out participant ID.
- `python eeg_paper_replication.py` runs the original pooled and calibration experiments. It saves updated plots under `runs/pooled/`.

The [model definitions](models.py) are shared across both experiments. Training used PyTorch 2.5.1 with CUDA, batch size 512, weighted cross-entropy, Adam and cosine learning-rate decay. The pooled and held-out runs used 300 epochs per fold. Calibration used 150 epochs per participant. Retraining on other hardware can produce slightly different results.

Original coursework by Jayant Munde and Shreyas Manchanda. The [shared repository](https://github.com/ShreyasManchanda/ResearchPaper) contains the original project files.
