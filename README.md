# EEG Task Classification

This academic project compares a convolutional network and a fully connected network on precomputed power spectral density features from BCI Competition III Dataset V. Each model predicts one of three tasks: imagined left-hand movement, imagined right-hand movement, or word generation.

Developed jointly by Jayant Munde and Shreyas Manchanda. This standalone edition uses the submitted implementation from the [original project](https://github.com/ShreyasManchanda/ResearchPaper/tree/60c7bae) and clarifies how its evaluation splits work.

## Run the experiment

With Python 3.10 and a fresh virtual environment, run:

```sh
python -m pip install -r requirements.txt
python -u eeg_paper_replication.py
```

The script downloads the PSD archive from the competition site and writes plots to `data_bci/`. It runs on CUDA when available and otherwise uses CPU. The original training schedule runs up to 300 epochs per fold.

Each input has 96 features across eight EEG channels and 12 frequency bins. The CNN reshapes them into an 8 × 12 grid. The DNN consumes the flat feature vector.

## Evaluation

- The pooled experiment standardizes each participant's data before pooling and uses stratified three-fold cross-validation over individual rows. Readers should interpret these scores as pooled task classification. The same participant can appear in training and evaluation, and fitting the scaler before the split can make scores optimistic.
- The calibration experiment uses a stratified holdout from each participant's labeled training sessions. An independent test of generalization would need separate participants or sessions, with preprocessing fit on training data only.
- The labels are mental tasks. The dataset and results do not validate an Alzheimer’s classifier.
