# IMDb Sentiment Classification and Transformer Experiments

This university course project (LUT, Advanced Data Analysis and Machine Learning) classifies text with classical and Transformer models.

- **Phase 1** builds a reproducible **TF-IDF unigram + logistic regression** baseline for IMDb movie review sentiment, with exploratory figures and one final evaluation on the official test set.
- **Phase 2** compares that baseline with a **small Transformer trained from scratch** and a **fine-tuned pre-trained DistilBERT** (`distilbert-base-uncased`), on IMDb and on the 77-class **BANKING77** intent dataset, and studies **which DistilBERT layers matter most** with a Pareto frontier of trained weights against test accuracy.

Reports: [ADAML_IMDB_Phase_1.pdf](ADAML_IMDB_Phase_1.pdf) and [ADAML_IMDB_Phase_2.pdf](ADAML_IMDB_Phase_2.pdf). Saved figures and machine-readable results are in [`output/`](output/).

## Repository layout

| Path | Contents |
| --- | --- |
| `data/` | Original IMDb train, test, and unsupervised Parquet files; scripts read but do not edit them. The unsupervised file is not used. |
| `src/split_data.py` | Checks labels and exact review overlap, removes ineligible training rows, and builds the fixed training/validation split in memory. |
| `src/text_features.py` | Cleans review text and fits training-only unigram TF-IDF features. |
| `src/visualize_eda.py` | Creates the IMDb class-balance, review-length, and two-dimensional Truncated SVD figures. |
| `src/train_logistic_baseline.py` | Compares six regularization strengths on the fixed validation split. |
| `src/evaluate_final_baseline.py` | Refits the locked baseline on eligible development data and evaluates the unchanged official test set. |
| `src/train_imdb_transformer.py` | Fine-tunes DistilBERT on IMDb and compares it with the baseline. |
| `src/run_banking77_experiment.py` | Creates BANKING77 figures and compares a bigram TF-IDF baseline with fine-tuned DistilBERT. |
| `src/train_scratch_transformer.py` | Trains a small Transformer from random weights on IMDb or BANKING77 and compares it with the baseline and DistilBERT. |
| `src/study_layer_finetuning.py` | Fine-tunes six DistilBERT layer settings on IMDb (head only, bottom/top 1 block, bottom/top 2 blocks, full network) and plots the Pareto frontier. |
| `output/` | Generated figures and result files. Model checkpoint folders are ignored by Git. |
| `ADAML_IMDB_Phase_1.pdf`, `ADAML_IMDB_Phase_2.pdf` | Phase reports. |

## Setup

Use Python **3.11 or newer**. From the repository root, create a virtual environment and install the packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `py -3 -m venv .venv` and `.venv\Scripts\Activate.ps1` for the first two commands.

Phase 1 runs on a normal CPU. The Phase 2 scripts need a GPU in practice; we ran them on Google Colab with a T4 GPU (Runtime → Change runtime type → T4 GPU). On the first run, the Phase 2 scripts download DistilBERT and BANKING77 from Hugging Face.

## Reproduce the workflow

Run all commands from the repository root. Each script loads the original data and recreates the same splits with seed 42.

### Phase 1: baseline

The Phase 1 scripts are independent of each other. The first two only print checks.

| Step | Command | Expected output |
| --- | --- | --- |
| 1. Audit the evaluation split | `python src/split_data.py` | Counts and disjointness checks printed as JSON. |
| 2. Check text features | `python src/text_features.py` | Training/validation matrix shapes and vocabulary size printed as JSON. |
| 3. Create EDA figures | `python src/visualize_eda.py` | `eda_class_distribution.png`, `eda_review_lengths.png`, `eda_tfidf_svd.png` |
| 4. Validation comparison | `python src/train_logistic_baseline.py` | `logistic_validation_results.csv`, `logistic_regularization_comparison.png`, `logistic_top_coefficients.csv` |
| 5. Final test evaluation | `python src/evaluate_final_baseline.py` | `final_test_results.json`, `final_test_confusion_matrix.png`, `final_test_roc_curve.png`, `final_test_error_examples.csv` |

Step 5 reads the official test labels and only reproduces the completed evaluation; it does not tune the model.

### Phase 2: Transformers

| Step | Command | Expected output | Approx. GPU time |
| --- | --- | --- | --- |
| 6. DistilBERT on IMDb | `python src/train_imdb_transformer.py` | `week5_imdb_transformer_comparison.json`, `week5_imdb_epoch_history.csv`, `transformer_training_curves.png`, `transformer_test_evaluation.png`, `transformer_vs_baseline_gains.csv` | about 10 min |
| 7. BANKING77 baseline and DistilBERT | `python src/run_banking77_experiment.py` | `week5_banking77_results.json`, `banking77_per_class_f1.csv`, `banking77_eda_lengths.png`, `banking77_eda_class_balance.png`, `banking77_eda_svd.png`, `banking77_model_comparison.png`, `banking77_transformer_cm.png` | 3–5 min |
| 8. Small Transformer from scratch | `python src/train_scratch_transformer.py --dataset imdb` and `--dataset banking77` | `week5_scratch_transformer_<dataset>.json`, `week5_scratch_transformer_<dataset>_curves.png`, `week5_scratch_vs_pretrained_<dataset>.csv` and `.png` | 1–2 min each |
| 9. Layer fine-tuning study | `python src/study_layer_finetuning.py` | `week5_layer_finetuning.json`, `week5_layer_finetuning_results.csv`, `week5_layer_pareto_frontier.png` | about 15–20 min |

Notes:

- Step 6 reads `output/final_test_results.json` (step 5) for the baseline numbers, and step 8 reads the saved results of steps 5–7 for its comparison table. Run them in this order.
- `train_scratch_transformer` has a `--quick` option for a short test run on small samples (1 epoch). Quick runs write files ending in `_quick` and do not overwrite real results.
- Steps 6 and 7 save model checkpoints to `output/transformer_best_ckpt/` and `output/banking77_transformer_ckpt/`. These are large and ignored by Git.
- Times are rough, from our single Colab T4 runs.

## Results

All numbers are on the official test sets. Every setting was run once with seed 42; no random seed study was done.

### Phase 1: IMDb baseline

The original labelled training file has 25,000 reviews. The split excludes **123** training reviews that also appear in the test file and **96** repeated training reviews, leaving **24,781** development reviews, split 80/20 by class into training and validation. Cleaning decodes HTML entities, removes tags, lowercases text, and normalizes whitespace. L2 logistic regression compares `C = 0.1, 1, 3, 10, 30, 100`, and **C = 10** was chosen by validation F1, supported by validation log loss.

| Measure | Validation, C = 10 | Final test |
| --- | ---: | ---: |
| Accuracy | 0.8995 | 0.8808 |
| Precision | 0.8946 | 0.8867 |
| Recall | 0.9068 | 0.8732 |
| F1 | 0.9006 | 0.8799 |
| ROC-AUC | - | 0.9513 |
| Log loss | 0.2521 | 0.2834 |

Validation and test numbers come from different fitted models (the final model is trained on all development reviews).

### Phase 2: Transformers against the baseline

| Dataset | Model | Weights (millions) | Test accuracy |
| --- | --- | ---: | ---: |
| IMDb | TF-IDF + logistic regression | 0.07 | 0.8808 |
| IMDb | Small Transformer from scratch | 4.22 | 0.8305 |
| IMDb | DistilBERT, fine-tuned | 66.96 | **0.9264** |
| BANKING77 | Bigram TF-IDF + logistic regression | 1.82 | **0.8925** |
| BANKING77 | Small Transformer from scratch | 4.19 | 0.8662 |
| BANKING77 | DistilBERT, fine-tuned | 67.01 | 0.8406 |

DistilBERT on BANKING77 was trained for only 5 epochs and its validation score was still improving, so that result should be read with care.

### Phase 2: Which DistilBERT layers to fine-tune (IMDb)

| Setting | Trained weights | Test accuracy | Pareto-optimal |
| --- | ---: | ---: | --- |
| Head only | 592,130 | 0.8059 | Yes |
| Bottom 1 block | 7,680,002 | 0.8796 | No |
| Top 1 block | 7,680,002 | 0.8896 | Yes |
| Bottom 2 blocks | 14,767,874 | 0.8939 | No |
| Top 2 blocks | 14,767,874 | 0.9014 | Yes |
| Full network | 66,955,010 | **0.9119** | Yes |

This study uses 256 tokens and 2 epochs, so its full-network result differs from step 6. See the [Phase 2 report](ADAML_IMDB_Phase_2.pdf) for the interpretation.
