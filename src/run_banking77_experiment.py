"""Evaluate baseline and Transformer on BANKING77 and visualize the dataset.

1. Load `PolyAI/banking77` from Hugging Face, check train/test exact text
   overlap and duplicates in `train`, and build a stratified 80/20 train/val
   split (`SEED = 42`) without altering the official test split.
2. Generate exploratory visualizations of query lengths, 77-class balance, and
   2D TF-IDF Truncated SVD structure in `output/`.
3. Tune L2 logistic regression on validation macro F1, fit on full eligible
   development data, and evaluate once on the official test set.
4. Fine-tune a 77-class Transformer on the training split, select the best
   checkpoint by validation macro F1, evaluate once on the official test set,
   and save comparison metrics and figures to `output/`.
"""

import csv
import json
from pathlib import Path
import random
import time

from datasets import load_dataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

if __package__:
    from .text_features import clean_review
else:
    from text_features import clean_review


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output"
DATASET_NAME = "PolyAI/banking77"
TRANSFORMER_MODEL = "distilbert-base-uncased"
SEED = 42
VAL_FRACTION = 0.20
C_GRID = (0.1, 1.0, 3.0, 10.0, 30.0, 100.0)
MAX_LENGTH = 96
BATCH_SIZE = 64 if torch.cuda.is_available() else 32
EPOCHS = 5
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1


def _seed_everything(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_and_split_banking77() -> dict:
    """Load BANKING77, audit leakage/duplicates, and build a stratified split."""
    ds = load_dataset(DATASET_NAME)
    label_names = list(ds["train"].features["label"].names)
    num_classes = len(label_names)

    raw_train_texts = [str(t) for t in ds["train"]["text"]]
    raw_train_labels = [int(y) for y in ds["train"]["label"]]
    test_texts = [str(t) for t in ds["test"]["text"]]
    test_labels = np.asarray([int(y) for y in ds["test"]["label"]], dtype=int)

    # Reject conflicting labels for identical raw training queries
    unique_train: dict[str, int] = {}
    for idx, (text, label) in enumerate(zip(raw_train_texts, raw_train_labels, strict=True)):
        if not text.strip():
            raise ValueError(f"Empty training query at row {idx}")
        if text in unique_train and unique_train[text] != label:
            raise ValueError(f"Conflicting labels for identical training text at row {idx}")
        unique_train[text] = label

    test_text_set = set(test_texts)
    overlap_rows = sum(text in test_text_set for text in raw_train_texts)
    eligible = [(text, label) for text, label in unique_train.items() if text not in test_text_set]
    removed_duplicates = len(raw_train_texts) - overlap_rows - len(eligible)

    rng = random.Random(SEED)
    by_class: dict[int, list[tuple[str, int]]] = {c: [] for c in range(num_classes)}
    for row in eligible:
        by_class[row[1]].append(row)

    train_rows: list[tuple[str, int]] = []
    val_rows: list[tuple[str, int]] = []
    for c in range(num_classes):
        rows = by_class[c]
        rng.shuffle(rows)
        val_n = max(1, round(len(rows) * VAL_FRACTION))
        val_rows.extend(rows[:val_n])
        train_rows.extend(rows[val_n:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    return {
        "label_names": label_names,
        "num_classes": num_classes,
        "train_texts": [t for t, _ in train_rows],
        "train_labels": np.asarray([y for _, y in train_rows], dtype=int),
        "val_texts": [t for t, _ in val_rows],
        "val_labels": np.asarray([y for _, y in val_rows], dtype=int),
        "test_texts": test_texts,
        "test_labels": test_labels,
        "audit": {
            "raw_train_rows": len(raw_train_texts),
            "train_test_exact_overlap_excluded": overlap_rows,
            "duplicate_train_rows_removed": removed_duplicates,
            "eligible_development_rows": len(eligible),
            "train_rows": len(train_rows),
            "val_rows": len(val_rows),
            "test_rows_unchanged": len(test_texts),
        },
    }


def _plot_banking77_eda(data: dict) -> dict:
    """Create EDA figures for BANKING77: lengths, 77-class balance, and SVD."""
    train_clean = [clean_review(t) for t in data["train_texts"]]
    val_clean = [clean_review(t) for t in data["val_texts"]]
    all_dev_clean = train_clean + val_clean
    all_dev_labels = np.concatenate([data["train_labels"], data["val_labels"]])
    num_classes = data["num_classes"]

    # 1. Query word length distribution (ECDF)
    word_lengths = np.fromiter((len(t.split()) for t in all_dev_clean), dtype=int)
    sorted_lens = np.sort(word_lengths)
    ecdf = np.arange(1, len(sorted_lens) + 1) / len(sorted_lens)

    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    ax.step(sorted_lens, ecdf, where="post", color="#386CB0", linewidth=2)
    ax.axvline(np.median(word_lengths), color="#E69F00", linestyle="--", linewidth=1.5,
               label=f"Median: {np.median(word_lengths):.1f} words")
    ax.set(
        xlabel="Query length (cleaned whitespace words)",
        ylabel="Cumulative share of dev queries",
        title="BANKING77: development query length distribution",
        ylim=(0, 1.01),
    )
    ax.grid(color="0.88", linewidth=0.7)
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUTPUT_DIR / "banking77_eda_lengths.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. Class sample distribution across all 77 intents (sorted)
    class_counts = np.bincount(all_dev_labels, minlength=num_classes)
    order = np.argsort(class_counts)
    fig, ax = plt.subplots(figsize=(10.5, 4.2), constrained_layout=True)
    ax.bar(np.arange(num_classes), class_counts[order], color="#386CB0", width=0.8)
    ax.set(
        xlabel="Intent class rank (sorted by dev count across 77 classes)",
        ylabel="Queries per class",
        title="BANKING77: class balance across 77 banking intents",
    )
    ax.grid(axis="y", color="0.88", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUTPUT_DIR / "banking77_eda_class_balance.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3. 2D Truncated SVD on TF-IDF features (plotting top-6 largest classes for clarity)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, norm="l2", sublinear_tf=True)
    x_dev = vec.fit_transform(all_dev_clean)
    svd = TruncatedSVD(n_components=2, n_iter=7, random_state=SEED)
    coords = svd.fit_transform(x_dev)

    top_classes = np.argsort(class_counts)[-6:][::-1]
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(7.4, 5.2), constrained_layout=True)
    for idx, c in enumerate(top_classes):
        mask = np.flatnonzero(all_dev_labels == c)
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=14,
            alpha=0.65,
            color=cmap(idx),
            label=data["label_names"][c][:24],
            edgecolors="none",
        )
    evr = svd.explained_variance_ratio_
    ax.set(
        xlabel=f"SVD component 1 ({100 * evr[0]:.1f}% variance)",
        ylabel=f"SVD component 2 ({100 * evr[1]:.1f}% variance)",
        title="BANKING77: 2D Truncated SVD (top-6 intents shown)",
    )
    ax.legend(loc="best", fontsize=8, frameon=True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUTPUT_DIR / "banking77_eda_svd.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "mean_dev_words": round(float(np.mean(word_lengths)), 2),
        "median_dev_words": float(np.median(word_lengths)),
        "max_dev_words": int(np.max(word_lengths)),
        "min_class_dev_count": int(class_counts.min()),
        "max_class_dev_count": int(class_counts.max()),
        "svd_explained_variance_ratio": [round(float(v), 4) for v in evr],
    }


def _multiclass_metrics(y_true: np.ndarray, probs: np.ndarray, labels: list[int]) -> dict[str, float]:
    """Compute accuracy, macro/weighted F1, and multiclass log loss."""
    preds = np.argmax(probs, axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(y_true, probs, labels=labels)),
    }


def _run_baseline(data: dict) -> dict:
    """Tune L2 logistic regression on validation macro F1, then evaluate on test."""
    train_clean = [clean_review(t) for t in data["train_texts"]]
    val_clean = [clean_review(t) for t in data["val_texts"]]
    test_clean = [clean_review(t) for t in data["test_texts"]]

    y_train = data["train_labels"]
    y_val = data["val_labels"]
    y_test = data["test_labels"]
    all_labels = list(range(data["num_classes"]))

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        norm="l2",
        use_idf=True,
        smooth_idf=True,
        sublinear_tf=True,
    )
    x_train = vec.fit_transform(train_clean)
    x_val = vec.transform(val_clean)

    val_rows = []
    best_c = C_GRID[0]
    best_val_macro_f1 = -1.0

    for c_val in C_GRID:
        clf = LogisticRegression(
            C=c_val,
            solver="lbfgs",
            max_iter=1000,
            random_state=SEED,
        )
        clf.fit(x_train, y_train)
        val_probs = clf.predict_proba(x_val)
        m = _multiclass_metrics(y_val, val_probs, all_labels)
        val_rows.append({"C": c_val, **m})
        if m["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = m["macro_f1"]
            best_c = c_val

    # Refit on combined eligible development texts and evaluate once on official test
    dev_clean = train_clean + val_clean
    y_dev = np.concatenate([y_train, y_val])
    full_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        norm="l2",
        use_idf=True,
        smooth_idf=True,
        sublinear_tf=True,
    )
    x_dev = full_vec.fit_transform(dev_clean)
    x_test = full_vec.transform(test_clean)

    t0 = time.perf_counter()
    final_clf = LogisticRegression(
        C=best_c,
        solver="lbfgs",
        max_iter=1000,
        random_state=SEED,
    )
    final_clf.fit(x_dev, y_dev)
    fit_sec = round(time.perf_counter() - t0, 2)

    test_probs = final_clf.predict_proba(x_test)
    test_preds = np.argmax(test_probs, axis=1)
    test_metrics = _multiclass_metrics(y_test, test_probs, all_labels)

    return {
        "model": f"TF-IDF (1,2)-grams + L2 LogisticRegression (C={best_c:g})",
        "selected_C": best_c,
        "validation_grid": val_rows,
        "test_metrics": test_metrics,
        "test_preds": test_preds,
        "dev_fit_seconds": fit_sec,
        "vocabulary_size": len(full_vec.vocabulary_),
    }


class IntentDataset(Dataset):
    """Tokenized dataset for multi-class intent classification."""

    def __init__(self, encodings: dict[str, list[list[int]]], labels: np.ndarray | None = None):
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
            item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


@torch.no_grad()
def _predict_multiclass_probs(
    model: AutoModelForSequenceClassification,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> np.ndarray:
    """Predict full class probability distributions across a DataLoader."""
    model.eval()
    chunks = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits.float(), dim=-1)
        chunks.append(probs.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _run_transformer(data: dict, device: torch.device) -> dict:
    """Fine-tune a 77-class Transformer, select by val macro F1, and test once."""
    num_classes = data["num_classes"]
    all_labels = list(range(num_classes))
    train_clean = [clean_review(t) for t in data["train_texts"]]
    val_clean = [clean_review(t) for t in data["val_texts"]]
    test_clean = [clean_review(t) for t in data["test_texts"]]

    tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL)
    train_enc = tokenizer(train_clean, truncation=True, padding="max_length", max_length=MAX_LENGTH)
    val_enc = tokenizer(val_clean, truncation=True, padding="max_length", max_length=MAX_LENGTH)
    test_enc = tokenizer(test_clean, truncation=True, padding="max_length", max_length=MAX_LENGTH)

    num_workers = 2 if torch.cuda.is_available() else 0
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        IntentDataset(train_enc, data["train_labels"]),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        IntentDataset(val_enc, data["val_labels"]),
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        IntentDataset(test_enc),
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        TRANSFORMER_MODEL, num_labels=num_classes
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = OUTPUT_DIR / "banking77_transformer_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_macro_f1 = -1.0
    history = []

    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out.loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.detach().cpu()) * len(labels)

        train_loss = running_loss / len(data["train_labels"])
        val_probs = _predict_multiclass_probs(model, val_loader, device, use_amp)
        val_m = _multiclass_metrics(data["val_labels"], val_probs, all_labels)

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_accuracy": round(val_m["accuracy"], 4),
            "val_macro_f1": round(val_m["macro_f1"], 4),
            "val_weighted_f1": round(val_m["weighted_f1"], 4),
            "val_log_loss": round(val_m["log_loss"], 4),
        }
        history.append(row)
        print(
            f"[BANKING77] Epoch {epoch}/{EPOCHS} | train_loss={train_loss:.4f} | "
            f"val_macro_f1={val_m['macro_f1']:.4f} | val_acc={val_m['accuracy']:.4f}"
        )

        if val_m["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_m["macro_f1"]
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)

    train_seconds = round(time.perf_counter() - t0, 2)
    best_model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    test_probs = _predict_multiclass_probs(best_model, test_loader, device, use_amp)
    test_preds = np.argmax(test_probs, axis=1)
    test_metrics = _multiclass_metrics(data["test_labels"], test_probs, all_labels)

    return {
        "model": f"{TRANSFORMER_MODEL} (77-way fine-tuned)",
        "train_seconds": train_seconds,
        "history": history,
        "test_metrics": test_metrics,
        "test_preds": test_preds,
    }


def _save_comparison_artifacts(
    data: dict,
    base_res: dict,
    tf_res: dict,
) -> None:
    """Save comparison bar chart, 77x77 confusion matrix, and hardest classes CSV."""
    y_test = data["test_labels"]
    label_names = data["label_names"]
    num_classes = data["num_classes"]
    all_labels = list(range(num_classes))

    # 1. Comparison chart (Accuracy & Macro F1 on test)
    metrics_keys = ["accuracy", "macro_f1", "weighted_f1"]
    base_vals = [base_res["test_metrics"][k] for k in metrics_keys]
    tf_vals = [tf_res["test_metrics"][k] for k in metrics_keys]

    x = np.arange(len(metrics_keys))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    ax.bar(x - width / 2, base_vals, width, label="TF-IDF + LogReg", color="#386CB0")
    ax.bar(x + width / 2, tf_vals, width, label=TRANSFORMER_MODEL, color="#E69F00")
    ax.set_xticks(x, ["Test Accuracy", "Test Macro F1", "Test Weighted F1"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("BANKING77: baseline vs. Transformer on official test set")
    ax.grid(axis="y", color="0.88", linewidth=0.7)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUTPUT_DIR / "banking77_model_comparison.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. Compact 77x77 confusion matrix heatmap for Transformer
    cm = confusion_matrix(y_test, tf_res["test_preds"], labels=all_labels)
    fig, ax = plt.subplots(figsize=(7.5, 6.5), constrained_layout=True)
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set(
        xlabel="Predicted intent ID (0–76)",
        ylabel="True intent ID (0–76)",
        title="BANKING77: Transformer test confusion matrix (77 classes)",
    )
    fig.colorbar(im, ax=ax, label="Queries", shrink=0.82)
    fig.savefig(OUTPUT_DIR / "banking77_transformer_cm.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 3. Per-class F1 table for Transformer (useful for error analysis in report)
    per_class_f1 = f1_score(y_test, tf_res["test_preds"], labels=all_labels, average=None, zero_division=0)
    per_class_base_f1 = f1_score(y_test, base_res["test_preds"], labels=all_labels, average=None, zero_division=0)
    rows = []
    for c in range(num_classes):
        support = int((y_test == c).sum())
        rows.append(
            {
                "class_id": c,
                "intent_name": label_names[c],
                "test_support": support,
                "transformer_f1": round(float(per_class_f1[c]), 4),
                "baseline_f1": round(float(per_class_base_f1[c]), 4),
                "f1_gain": round(float(per_class_f1[c] - per_class_base_f1[c]), 4),
            }
        )
    rows.sort(key=lambda r: r["transformer_f1"])
    with (OUTPUT_DIR / "banking77_per_class_f1.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    _seed_everything(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = _load_and_split_banking77()
    eda_summary = _plot_banking77_eda(data)
    base_res = _run_baseline(data)
    tf_res = _run_transformer(data, device=device)
    _save_comparison_artifacts(data, base_res, tf_res)

    deltas = {
        k: round(tf_res["test_metrics"][k] - base_res["test_metrics"][k], 4)
        for k in ("accuracy", "macro_f1", "weighted_f1", "log_loss")
    }

    report_payload = {
        "dataset": DATASET_NAME,
        "device": str(device),
        "seed": SEED,
        "audit": data["audit"],
        "eda_summary": eda_summary,
        "baseline": {
            k: v for k, v in base_res.items() if k != "test_preds"
        },
        "transformer": {
            k: v for k, v in tf_res.items() if k != "test_preds"
        },
        "transformer_minus_baseline_test_delta": deltas,
    }

    (OUTPUT_DIR / "week5_banking77_results.json").write_text(
        json.dumps(report_payload, indent=2) + "\n"
    )
    print(json.dumps(report_payload, indent=2))


if __name__ == "__main__":
    main()