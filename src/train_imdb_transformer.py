"""Train a Transformer classifier on IMDb and compare it to the Week 3 baseline.

1. Load the exact Week 3 development/test splits (with local Parquet fallback to
   Hugging Face `stanfordnlp/imdb` on Colab) and apply `clean_review`.
2. Deduplicate post-cleaning collisions across train/validation so no cleaned
   review text spans both training and validation sets.
3. Fine-tune a pre-trained Hugging Face sequence classifier on the training split,
   selecting the best checkpoint by validation F1 (with validation log loss logged).
4. Evaluate the selected Transformer once on the unchanged 25,000-row official test
   set and compare it against the logistic regression baseline.
5. Save metrics, figures, and error/disagreement examples to `output/`.
"""

import csv
import json
from pathlib import Path
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

if __package__:
    from .split_data import DATA_DIR, EvaluationSplits, LabelledSplit, SEED, VALIDATION_FRACTION, make_splits
    from .text_features import clean_review, make_vectorizer
else:
    from split_data import DATA_DIR, EvaluationSplits, LabelledSplit, SEED, VALIDATION_FRACTION, make_splits
    from text_features import clean_review, make_vectorizer


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output"
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 384
BATCH_SIZE = 32 if torch.cuda.is_available() else 16
EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
BASELINE_C = 10.0


def _seed_everything(seed: int = SEED) -> None:
    """Set Python, NumPy, and PyTorch seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_imdb_from_hf_if_needed() -> tuple[list[str], list[int], list[str], list[int]]:
    """Fallback loader when running on Colab without local `data/*.parquet` files."""
    from datasets import load_dataset

    ds = load_dataset("stanfordnlp/imdb")
    raw_train_texts = [str(x) for x in ds["train"]["text"]]
    raw_train_labels = [int(x) for x in ds["train"]["label"]]
    test_texts = [str(x) for x in ds["test"]["text"]]
    test_labels = [int(x) for x in ds["test"]["label"]]
    return raw_train_texts, raw_train_labels, test_texts, test_labels


def _build_splits_with_fallback() -> tuple[EvaluationSplits, list[str], np.ndarray]:
    """Use local Parquet splits when present; otherwise mirror `make_splits()` from HF."""
    has_local_parquet = (
        DATA_DIR.exists()
        and len(list(DATA_DIR.glob("train-*.parquet"))) == 1
        and len(list(DATA_DIR.glob("test-*.parquet"))) == 1
    )
    if has_local_parquet:
        splits = make_splits()
        test_path = sorted(DATA_DIR.glob("test-*.parquet"))[0]
        table = pq.read_table(test_path, columns=["text", "label"])
        test_texts = table.column("text").to_pylist()
        test_labels = np.asarray(table.column("label").to_pylist(), dtype=int)
        return splits, test_texts, test_labels

    raw_texts, raw_labels, test_texts, test_labels_list = _load_imdb_from_hf_if_needed()
    test_labels = np.asarray(test_labels_list, dtype=int)

    unique: dict[str, int] = {}
    for idx, (text, label) in enumerate(zip(raw_texts, raw_labels, strict=True)):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Invalid training review at row {idx}")
        if text in unique and unique[text] != label:
            raise ValueError(f"Conflicting labels for identical training text at row {idx}")
        unique[text] = label

    test_text_set = set(test_texts)
    overlap_rows = sum(text in test_text_set for text in raw_texts)
    eligible = [(text, label) for text, label in unique.items() if text not in test_text_set]
    removed_duplicates = len(raw_texts) - overlap_rows - len(eligible)

    rng = random.Random(SEED)
    by_label: dict[int, list[tuple[str, int]]] = {0: [], 1: []}
    for row in eligible:
        by_label[row[1]].append(row)

    train_rows: list[tuple[str, int]] = []
    val_rows: list[tuple[str, int]] = []
    for label in (0, 1):
        rows = by_label[label]
        rng.shuffle(rows)
        val_size = round(len(rows) * VALIDATION_FRACTION)
        val_rows.extend(rows[:val_size])
        train_rows.extend(rows[val_size:])
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    summary = {
        "seed": SEED,
        "validation_fraction": VALIDATION_FRACTION,
        "raw_train_rows": len(raw_texts),
        "train_rows_excluded_for_test_overlap": overlap_rows,
        "duplicate_train_rows_removed_after_overlap": removed_duplicates,
        "eligible_unique_rows": len(eligible),
        "training_rows": len(train_rows),
        "validation_rows": len(val_rows),
        "official_test_rows_unchanged": len(test_texts),
    }
    splits = EvaluationSplits(
        train=LabelledSplit(*map(list, zip(*train_rows, strict=True))),
        validation=LabelledSplit(*map(list, zip(*val_rows, strict=True))),
        summary=summary,
    )
    return splits, test_texts, test_labels


def _deduplicate_cleaned_splits(
    cleaned_train: list[str],
    train_labels: list[int],
    cleaned_val: list[str],
    val_labels: list[int],
) -> tuple[list[str], list[int], list[str], list[int], dict[str, int]]:
    """Remove duplicate cleaned strings within and across train and validation splits."""
    seen_train: set[str] = set()
    out_train_texts: list[str] = []
    out_train_labels: list[int] = []
    train_dups_removed = 0

    for txt, lbl in zip(cleaned_train, train_labels, strict=True):
        if txt in seen_train:
            train_dups_removed += 1
            continue
        seen_train.add(txt)
        out_train_texts.append(txt)
        out_train_labels.append(int(lbl))

    seen_val: set[str] = set()
    out_val_texts: list[str] = []
    out_val_labels: list[int] = []
    val_dups_or_overlaps_removed = 0

    for txt, lbl in zip(cleaned_val, val_labels, strict=True):
        if txt in seen_train or txt in seen_val:
            val_dups_or_overlaps_removed += 1
            continue
        seen_val.add(txt)
        out_val_texts.append(txt)
        out_val_labels.append(int(lbl))

    stats = {
        "train_cleaned_duplicates_removed": train_dups_removed,
        "val_cleaned_duplicates_or_train_overlaps_removed": val_dups_or_overlaps_removed,
        "final_cleaned_train_rows": len(out_train_texts),
        "final_cleaned_val_rows": len(out_val_texts),
    }
    return out_train_texts, out_train_labels, out_val_texts, out_val_labels, stats


class ReviewDataset(Dataset):
    """Tokenized PyTorch dataset for sequence classification."""

    def __init__(self, encodings: dict[str, list[list[int]]], labels: list[int] | None = None):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def _compute_metrics(y_true: np.ndarray, probs_pos: np.ndarray) -> dict[str, float]:
    """Compute standard binary classification metrics plus log loss and ROC-AUC."""
    probs_2d = np.column_stack([1.0 - probs_pos, probs_pos])
    preds = (probs_pos >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, preds, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs_pos)),
        "log_loss": float(log_loss(y_true, probs_2d, labels=[0, 1])),
    }


@torch.no_grad()
def _predict_probs(
    model: AutoModelForSequenceClassification,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> np.ndarray:
    """Return predicted positive-class probabilities across a DataLoader."""
    model.eval()
    all_probs: list[np.ndarray] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        all_probs.append(probs.cpu().numpy())
    return np.concatenate(all_probs, axis=0)


def _train_transformer(
    train_texts: list[str],
    train_labels: list[int],
    val_texts: list[str],
    val_labels: list[int],
    device: torch.device,
) -> tuple[AutoModelForSequenceClassification, AutoTokenizer, list[dict], Path]:
    """Fine-tune the Transformer and save the checkpoint with highest validation F1."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_enc = tokenizer(
        train_texts, truncation=True, padding="max_length", max_length=MAX_LENGTH
    )
    val_enc = tokenizer(
        val_texts, truncation=True, padding="max_length", max_length=MAX_LENGTH
    )

    train_loader = DataLoader(
        ReviewDataset(train_enc, train_labels),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2 if torch.cuda.is_available() else 0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        ReviewDataset(val_enc, val_labels),
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        num_workers=2 if torch.cuda.is_available() else 0,
        pin_memory=torch.cuda.is_available(),
    )

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = OUTPUT_DIR / "transformer_best_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    history: list[dict] = []
    y_val_arr = np.asarray(val_labels, dtype=int)

    for epoch in range(1, EPOCHS + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.detach().cpu()) * len(labels)

        train_loss = running_loss / len(train_labels)
        val_probs = _predict_probs(model, val_loader, device, use_amp)
        val_metrics = _compute_metrics(y_val_arr, val_probs)
        elapsed = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_log_loss": val_metrics["log_loss"],
            "epoch_seconds": round(elapsed, 2),
        }
        history.append(row)
        print(
            f"Epoch {epoch}/{EPOCHS} ({elapsed:.1f}s) | "
            f"train_loss={train_loss:.4f} | val_f1={val_metrics['f1']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | val_log_loss={val_metrics['log_loss']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)

    best_model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    return best_model, tokenizer, history, ckpt_dir


def _run_baseline_comparison(
    dev_texts: list[str],
    dev_labels: np.ndarray,
    test_texts: list[str],
    test_labels: np.ndarray,
) -> dict:
    """Load saved Week 3 final test results if present; otherwise fit C=10 baseline."""
    saved_path = OUTPUT_DIR / "final_test_results.json"
    if saved_path.exists():
        saved = json.loads(saved_path.read_text())
        return {
            "source": "output/final_test_results.json",
            "model": saved.get("model", "TF-IDF unigrams + L2 logistic regression (C=10)"),
            "test_metrics": saved["test_metrics"],
            "confusion_matrix": saved["confusion_matrix_true_rows_predicted_columns"],
        }

    vectorizer = make_vectorizer()
    dev_x = vectorizer.fit_transform(dev_texts)
    test_x = vectorizer.transform(test_texts)
    clf = LogisticRegression(
        C=BASELINE_C, l1_ratio=0, solver="liblinear", max_iter=1000, random_state=SEED
    )
    clf.fit(dev_x, dev_labels)
    probs = clf.predict_proba(test_x)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "source": "fitted_on_eligible_dev_pool",
        "model": f"TF-IDF unigrams + L2 logistic regression (C={BASELINE_C:g})",
        "test_metrics": _compute_metrics(test_labels, probs),
        "confusion_matrix": confusion_matrix(test_labels, preds, labels=[0, 1]).tolist(),
    }


def _plot_training_curves(history: list[dict]) -> None:
    """Plot validation F1 and log loss across fine-tuning epochs."""
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)

    axes[0].plot(epochs, [r["val_f1"] for r in history], "o-", color="#386CB0", linewidth=2)
    axes[0].set(
        xlabel="Epoch",
        ylabel="Validation F1",
        title=f"{MODEL_NAME}: validation F1",
        xticks=epochs,
    )
    axes[0].grid(color="0.88", linewidth=0.7)
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].plot(epochs, [r["val_log_loss"] for r in history], "o-", color="#E69F00", linewidth=2)
    axes[1].set(
        xlabel="Epoch",
        ylabel="Validation log loss",
        title=f"{MODEL_NAME}: validation log loss",
        xticks=epochs,
    )
    axes[1].grid(color="0.88", linewidth=0.7)
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.savefig(OUTPUT_DIR / "transformer_training_curves.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_test_confusion_and_roc(y_true: np.ndarray, probs_pos: np.ndarray, auc: float) -> None:
    """Save test confusion matrix and ROC curve for the Transformer."""
    preds = (probs_pos >= 0.5).astype(int)
    matrix = confusion_matrix(y_true, preds, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, probs_pos)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), constrained_layout=True)

    im = axes[0].imshow(matrix, cmap="Blues", vmin=0)
    axes[0].set_xticks((0, 1), ("Negative", "Positive"))
    axes[0].set_yticks((0, 1), ("Negative", "Positive"))
    axes[0].set(
        xlabel="Predicted sentiment",
        ylabel="True sentiment",
        title="Transformer: test confusion matrix",
    )
    thresh = matrix.max() / 2
    for r in (0, 1):
        for c in (0, 1):
            axes[0].text(
                c,
                r,
                f"{matrix[r, c]:,}",
                ha="center",
                va="center",
                color="white" if matrix[r, c] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )
    fig.colorbar(im, ax=axes[0], label="Reviews", shrink=0.82)

    axes[1].plot(fpr, tpr, color="#386CB0", linewidth=2, label=f"Transformer (AUC = {auc:.3f})")
    axes[1].plot((0, 1), (0, 1), linestyle="--", color="0.5", label="Chance")
    axes[1].set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="Transformer: test ROC curve",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axes[1].grid(color="0.9", linewidth=0.7)
    axes[1].legend(loc="lower right", frameon=False)
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.savefig(OUTPUT_DIR / "transformer_test_evaluation.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _save_disagreement_examples(
    test_texts: list[str],
    test_labels: np.ndarray,
    tf_probs: np.ndarray,
    baseline_probs: np.ndarray,
) -> None:
    """Save test reviews where the Transformer is right and the linear baseline is wrong."""
    tf_preds = (tf_probs >= 0.5).astype(int)
    base_preds = (baseline_probs >= 0.5).astype(int)

    idxs = np.flatnonzero((tf_preds == test_labels) & (base_preds != test_labels))
    if len(idxs) == 0:
        return
    tf_conf = np.where(tf_preds[idxs] == 1, tf_probs[idxs], 1.0 - tf_probs[idxs])
    order = idxs[np.argsort(-tf_conf)][:8]

    rows = []
    for i in order:
        rows.append(
            {
                "test_index": int(i),
                "true_label": int(test_labels[i]),
                "transformer_pred": int(tf_preds[i]),
                "transformer_prob_pos": round(float(tf_probs[i]), 4),
                "baseline_pred": int(base_preds[i]),
                "baseline_prob_pos": round(float(baseline_probs[i]), 4),
                "cleaned_excerpt": clean_review(test_texts[i])[:280],
            }
        )

    out_csv = OUTPUT_DIR / "transformer_vs_baseline_gains.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    _seed_everything(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits, test_texts, test_labels = _build_splits_with_fallback()

    cleaned_train = [clean_review(t) for t in splits.train.texts]
    cleaned_val = [clean_review(t) for t in splits.validation.texts]
    cleaned_test = [clean_review(t) for t in test_texts]

    if any(not t for t in cleaned_train + cleaned_val + cleaned_test):
        raise ValueError("A review became empty after text cleaning")

    dedup_train_texts, dedup_train_labels, dedup_val_texts, dedup_val_labels, dedup_stats = (
        _deduplicate_cleaned_splits(
            cleaned_train,
            splits.train.labels,
            cleaned_val,
            splits.validation.labels,
        )
    )
    cleaned_dev = dedup_train_texts + dedup_val_texts
    dev_labels = np.asarray(dedup_train_labels + dedup_val_labels, dtype=int)

    test_cleaned_matches_dev = sum(1 for txt in cleaned_test if txt in set(cleaned_dev))
    print(
        f"Cleaned dedup stats: {dedup_stats} | "
        f"test rows matching cleaned dev: {test_cleaned_matches_dev}"
    )

    t_start = time.perf_counter()
    model, tokenizer, history, ckpt_dir = _train_transformer(
        dedup_train_texts,
        dedup_train_labels,
        dedup_val_texts,
        dedup_val_labels,
        device=device,
    )
    train_seconds = round(time.perf_counter() - t_start, 2)

    test_enc = tokenizer(
        cleaned_test, truncation=True, padding="max_length", max_length=MAX_LENGTH
    )
    test_loader = DataLoader(
        ReviewDataset(test_enc),
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        num_workers=2 if torch.cuda.is_available() else 0,
        pin_memory=torch.cuda.is_available(),
    )
    tf_test_probs = _predict_probs(model, test_loader, device, use_amp=(device.type == "cuda"))
    tf_test_metrics = _compute_metrics(test_labels, tf_test_probs)
    tf_test_preds = (tf_test_probs >= 0.5).astype(int)
    tf_cm = confusion_matrix(test_labels, tf_test_preds, labels=[0, 1]).tolist()

    _plot_training_curves(history)
    _plot_test_confusion_and_roc(test_labels, tf_test_probs, tf_test_metrics["roc_auc"])

    vectorizer = make_vectorizer()
    dev_x = vectorizer.fit_transform(cleaned_dev)
    test_x = vectorizer.transform(cleaned_test)
    base_clf = LogisticRegression(
        C=BASELINE_C, l1_ratio=0, solver="liblinear", max_iter=1000, random_state=SEED
    )
    base_clf.fit(dev_x, dev_labels)
    base_test_probs = base_clf.predict_proba(test_x)[:, 1]
    base_ref = _run_baseline_comparison(cleaned_dev, dev_labels, cleaned_test, test_labels)
    _save_disagreement_examples(test_texts, test_labels, tf_test_probs, base_test_probs)

    base_metrics = base_ref["test_metrics"]
    deltas = {
        k: round(tf_test_metrics[k] - base_metrics[k], 4)
        for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss")
    }

    best_epoch_row = max(history, key=lambda r: (r["val_f1"], -r["val_log_loss"]))
    summary = {
        "model_name": MODEL_NAME,
        "device": str(device),
        "seed": SEED,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "cleaned_deduplication_stats": dedup_stats,
        "test_rows_matching_cleaned_dev": test_cleaned_matches_dev,
        "training_wall_seconds": train_seconds,
        "best_checkpoint_dir": str(ckpt_dir),
        "best_validation_epoch": best_epoch_row,
        "validation_history": history,
        "transformer_test_metrics": tf_test_metrics,
        "transformer_test_confusion_matrix": tf_cm,
        "baseline_comparison": base_ref,
        "transformer_minus_baseline_test_delta": deltas,
    }

    (OUTPUT_DIR / "week5_imdb_transformer_comparison.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    with (OUTPUT_DIR / "week5_imdb_epoch_history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()