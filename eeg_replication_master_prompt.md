# MASTER PROMPT — EEG PAPER REPLICATION NOTEBOOK

You are to implement this project as faithfully as possible to the paper.
Do **not** improve the method.
Do **not** redesign the architecture.
Do **not** add extra preprocessing, augmentation, or tricks unless the paper is missing a detail.

The goal is **paper replication**, not optimization.

---

## 0) Output Requirements

Produce a **single Jupyter Notebook-style implementation**.

The notebook must:

* be fully runnable top-to-bottom
* use **Python**
* use **PyTorch**
* be clean, modular, and readable
* contain markdown section headers and executable code cells
* avoid pseudo-code

If something in the paper is underspecified, keep it as a named configuration value and state the assumption clearly in the notebook.

---

## 1) Project Goal

Recreate the EEG classification pipeline described in the paper using:

* the same dataset
* the same preprocessing logic
* the same feature representation
* the same architecture family

Priority: **fidelity to paper > performance**.

---

## 2) Dataset

Use **BCI Competition III Dataset V**. The official dataset description states there are 3 subjects, 4 non-feedback sessions per subject, 3 mental tasks, class labels 2/3/7, 8 centro-parietal channels, precomputed PSD features, and a 96-dimensional representation from 8 channels × 12 frequency components in the 8–30 Hz band.

**File format**: The dataset files are in MATLAB `.mat` format. Use `scipy.io.loadmat` to load them. The expected keys are:
* `classlabel` — integer label per trial (values 2, 3, or 7)
* `features` — 2D array of shape `(n_trials, 96)` containing precomputed PSD features

If the actual key names differ, document the assumption at the top of the loader function.

Keep these dataset constants fixed:

* **3 subjects**
* **4 non-feedback sessions per subject**
* **3 mental tasks**

  * left hand movement
  * right hand movement
  * word generation
* class labels:

  * left = **2**
  * right = **3**
  * word = **7**
* **8 centro-parietal channels**
* PSD features
* **96 total features** (8 channels × 12 frequency components)
* frequency band: **8–30 Hz**

Do **not** fabricate dataset structure.
Do **not** mix subjects before the averaging step.
Do **not** invent extra labels or tasks.

---

## 3) Core Preprocessing Logic

Implement the preprocessing exactly as described in the paper.

### Step 1: Reorder by task

For each subject, group the training samples by the mental task performed.

### Step 2: Average PSD per task

For each subject and each of the three tasks:

* compute the mean PSD vector across the corresponding training samples

### Step 3: Pairwise subject averaging

Combine two subjects by averaging their task-wise mean PSD vectors.

### Step 4: Leave one subject out

Use the remaining subject as the test subject.

### Step 5: Cross-validation over subjects

Run all three folds:

* Subject 1 + Subject 2 → train, Subject 3 → test
* Subject 1 + Subject 3 → train, Subject 2 → test
* Subject 2 + Subject 3 → train, Subject 1 → test

This subject-wise averaging and leave-one-subject-out structure must remain unchanged.

Do **not** shuffle subjects across folds.
Do **not** leak test data into preprocessing statistics.

---

## 4) Feature Representation

Use the paper's PSD feature representation as the model input. The official dataset description gives a 96-dimensional PSD feature vector based on 8 channels and 12 frequency components in the 8–30 Hz range.

Constraints:

* input feature vector length: **96**
* PSD band: **8–30 Hz**
* channels: **8 centro-parietal channels**
* do not alter the feature length
* do not replace PSD with other signal features

### CNN Input Reshape

The 96-dimensional PSD vector must be reshaped into a 2D spatial map for CNN input using the following fixed strategy:

* reshape to **(1, 8, 12)** — 1 channel, 8 rows (EEG channels), 12 columns (frequency bins)
* this corresponds directly to the physical meaning: channels × frequency components
* the reshape is reversible: `x.reshape(8, 12)` recovers the original structure
* do **not** interpolate, pad, or alter values during reshaping

State this reshape assumption explicitly in the notebook. Keep the reshape dimensions as named constants `N_CHANNELS = 8` and `N_FREQ_BINS = 12`.

---

## 5) CNN Model (PRIMARY TARGET)

Recreate the CNN architecture as the main target model.

Use:

* **5 convolutional layers**
* **2 fully connected layers**
* **1 output layer with 3 units**
* ReLU activations
* Dropout
* Batch normalization
* Max pooling after the first four convolution layers
* L2 regularization

Paper-stated CNN details:

* first convolution layer: **32 filters**
* remaining convolution layers: **16 filters**
* kernel size: **3 × 3** (use `padding=1` to preserve spatial dimensions)
* dropout rate in CNN blocks: **0.3**
* L2 regularization: **0.01** (implemented as `weight_decay` in the optimizer)

**Fully connected layer widths** (paper unspecified — assumption):

* FC1: **128 units**
* FC2: **64 units**

Keep these as named constants `FC1_UNITS = 128` and `FC2_UNITS = 64` at the top of the notebook. State clearly that these values are assumed defaults.

Do **not** add:

* residual blocks
* attention layers
* transformers
* architecture changes not present in the CNN section

---

## 6) DNN Model (SECONDARY REFERENCE)

The paper also includes a DNN branch. Treat it as a reference experiment.

Use the best reported DNN topology:

* **5 hidden layers: 12, 24, 12, 24, 12**

Other DNN variants may be implemented only as optional comparison runs.

Use:

* ReLU activations
* softmax output
* dropout if needed, with conservative defaults

---

## 7) Training Setup

Use:

* loss function: **cross-entropy**
* optimizer: **Adam**
* learning rate: **0.001** (assumption — paper unspecified; keep as `LR = 0.001`)
* batch size: **10**
* epochs: **64**
* activation: **ReLU**
* L2 regularization via `weight_decay=0.01` in the Adam optimizer

Keep all of the following as named constants at the top of the notebook:

```python
LR          = 0.001   # assumption: paper does not specify
BATCH_SIZE  = 10
EPOCHS      = 64
DROPOUT     = 0.3
L2_LAMBDA   = 0.01
FC1_UNITS   = 128     # assumption: paper does not specify FC widths
FC2_UNITS   = 64      # assumption: paper does not specify FC widths
```

Do **not** introduce:

* learning-rate schedulers
* warmup
* early stopping
* hyperparameter search
* advanced regularization tricks

---

## 8) Evaluation

For each fold, report:

* accuracy
* macro F1 score
* confusion matrix
* subject-wise accuracy if possible

At the end, report:

* average accuracy across all 3 folds
* average macro F1 across all 3 folds

Keep evaluation subject-wise and fold-wise, not sample-wise only.

**F1 averaging**: use `average='macro'` (assumption — paper does not specify micro vs macro). State this explicitly.

---

## 9) Reproducibility

Set and fix:

* random seed
* NumPy seed
* PyTorch seed
* deterministic behavior where possible

Use this reproducibility block at the top of the notebook:

```python
import random
import numpy as np
import torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
```

Do not shuffle subjects across folds.
Do not leak test data into preprocessing statistics.

---

## 10) Notebook Structure

Your notebook must contain these sections in order:

1. Title and objective
2. Imports and configuration (all named constants here)
3. Reproducibility setup
4. Dataset loading (`scipy.io.loadmat`-based loader with documented key assumptions)
5. Task-wise grouping
6. PSD averaging pipeline
7. Cross-validation setup
8. CNN model definition (with reshape documented)
9. Optional DNN model definition
10. Training loop
11. Evaluation metrics
12. Fold-wise results
13. Final summary

---

## 11) Explicit Exclusions

Do **not** include:

* transformers
* vision transformers
* EEG augmentation
* alternative datasets
* hyperparameter search frameworks
* architecture modifications beyond the paper

Ignore unrelated sections in the paper and stick to the EEG PSD + DNN/CNN methodology.

---

## 12) Handling Missing Details

If the paper does not specify a value:

1. state the assumption explicitly in a markdown cell above the relevant code
2. choose the simplest reasonable default
3. define it as a named constant at the top of the notebook

The following values are confirmed assumptions and must be documented as such:

| Parameter | Assumed Value | Reason |
|---|---|---|
| Learning rate | 0.001 | Paper silent; Adam default |
| FC1 width | 128 | Paper silent; conservative standard |
| FC2 width | 64 | Paper silent; conservative standard |
| CNN input reshape | (1, 8, 12) | Channels × frequency bins |
| F1 averaging | macro | Paper silent; standard for multi-class |

Do **not** improve the method while filling gaps.

---

## 13) Success Criteria

The implementation is correct if:

* the dataset loading uses `scipy.io.loadmat` and matches BCI Competition III Dataset V file structure
* the PSD-based 96-feature pipeline is preserved with an (1, 8, 12) reshape for CNN input
* task-wise averaging is implemented
* subject-wise leave-one-subject-out testing is implemented
* the CNN uses 5 conv layers, 2 FC layers, and a 3-class output
* results fall in the same general range as the paper

Expected performance should be close to the paper's reported range, but exact numbers may vary slightly because of missing implementation details.

---

## FINAL INSTRUCTION

Implement the paper as faithfully as possible.

Reproduction > Optimization
Simplicity > Creativity
Fidelity > Performance
