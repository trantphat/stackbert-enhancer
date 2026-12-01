# StackBERT-Enhancer

StackBERT-Enhancer predicts whether a 200 bp DNA sequence is an enhancer and, for enhancers, whether it is strong or weak. It fine-tunes four DNABERT models with k-mer sizes 3, 4, 5, and 6, then combines them with an Extra Trees meta-classifier. Layer II starts from the Layer I weights and is fine-tuned on strength labels.

## Layout

```text
src/stackbert_enhancer/   model and training code
scripts/train/            training entry point
scripts/eval/             evaluation entry point
data/                     iEnhancer-2L k-mer tables and sequences
results/predictions/      saved base-model probabilities
```

## Setup

```sh
conda env create -f environment.yml
conda activate stackbert
pip install --require-hashes -r requirements.lock
pip install --no-deps -e .
```

For CPU only, use `pip install -e .`.

## Data

The repo uses the iEnhancer-2L benchmark. Layer I has 2,968 training and 400 test sequences. Layer II has 1,484 training and 200 test sequences.

The k-mer tables are in `data/enhancer_identification/` and `data/enhancer_classification/`. Each line has space-separated k-mers, a tab, then a binary label. Layer I uses 0 for non-enhancers and 1 for enhancers. Layer II uses 0 for weak enhancers and 1 for strong enhancers.

## Reproduce the results

The saved predictions in `results/predictions/` reproduce the tables below without retraining. Prediction arrays have shape `(4, N, 1)` and label arrays have shape `(4, N)`.

```python
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

base = "results/predictions/identifier"
X_train = np.load(f"{base}/train_predictions.npy")[:, :, 0].T
y_train = np.load(f"{base}/train_labels.npy")[0].astype(int)
X_test = np.load(f"{base}/test_predictions.npy")[:, :, 0].T

model = ExtraTreesClassifier(n_estimators=1000, random_state=42)
model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)[:, 1]
```

Use `classifier` and threshold 0.747 for Layer II.

## Training

Layer I 4-mer example:

```sh
python scripts/train/train_ddp.py \
    --task identifier \
    --kmer 4 \
    --model-path zhihan1996/DNA_bert_4 \
    --train-data data/enhancer_identification/4-mer_identification_train.txt \
    --test-data data/enhancer_identification/4-mer_identification_test.txt \
    --output-dir outputs/identifier \
    --run-name 4-mer \
    --epochs 50 \
    --learning-rate 1e-4 \
    --l2-lambda 3e-5 \
    --l2-mode squared
```

Layer II starts from the Layer I checkpoint:

```sh
python scripts/train/train_ddp.py \
    --task classifier \
    --kmer 4 \
    --model-path outputs/identifier/4-mer \
    --train-data data/enhancer_classification/4-mer_classification_train.txt \
    --test-data data/enhancer_classification/4-mer_classification_test.txt \
    --output-dir outputs/classifier \
    --run-name 4-mer \
    --epochs 92 \
    --learning-rate 1e-4 \
    --l2-lambda 2e-5 \
    --l2-mode squared
```

For other k-mer sizes, use the matching data files and `zhihan1996/DNA_bert_{k}`.

## Evaluation

```sh
python scripts/eval/evaluate.py \
    --predictions outputs/identifier/4-mer/test_probabilities.npz \
    --threshold 0.75 \
    --train-data data/enhancer_identification/4-mer_identification_train.txt \
    --test-data data/enhancer_identification/4-mer_identification_test.txt \
    --output results/identifier_4mer.json
```

## Results

| Layer | Test ACC | Test AUC |
|---|---:|---:|
| I | 0.8350 | 0.8652 |
| II | 0.9500 | 0.9900 |

| Layer | CV | ACC | AUC |
|---|---|---:|---:|
| I | 5-fold | 0.9175 | 0.9383 |
| I | 10-fold | 0.9178 | 0.9392 |
| II | 5-fold | 0.9373 | 0.9734 |
| II | 10-fold | 0.9387 | 0.9719 |
