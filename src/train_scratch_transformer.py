"""Train a small Transformer classifier from scratch on IMDb or BANKING77.

1. Load exactly the same train/validation/test splits as the other Week 5
   scripts (IMDb: Week 3 splits + post-cleaning deduplication; BANKING77:
   stratified 80/20 split with seed 42) and apply `clean_review`.
2. Turn text into token IDs with the DistilBERT tokenizer. Only the tokenizer
   (the word-piece vocabulary) is reused; no pre-trained weights are loaded.
3. Build a small Transformer encoder in PyTorch with randomly initialized
   weights: token + position embeddings -> 2 encoder blocks -> masked mean
   pooling -> linear classification layer.
4. Train it, select the epoch with the best validation F1 (IMDb) or macro F1
   (BANKING77), and evaluate once on the unchanged official test set.
5. Compare against the saved TF-IDF baseline and fine-tuned DistilBERT results
   (read from `output/`, not retrained) and save metrics and figures.

Usage (from the repository root):
    python -m src.train_scratch_transformer --dataset imdb
    python -m src.train_scratch_transformer --dataset banking77
Add `--quick` for a fast smoke test on small random subsets (1 epoch); quick
runs write files with a `_quick` suffix and do not overwrite real results.
"""

import argparse
import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

if __package__:
    from .split_data import SEED
    from .text_features import clean_review
    from .train_imdb_transformer import (
        MODEL_NAME as TOKENIZER_NAME,
        _build_splits_with_fallback,
        _compute_metrics,
        _deduplicate_cleaned_splits,
        _seed_everything,
    )
    from .run_banking77_experiment import (
        IntentDataset,
        _load_and_split_banking77,
        _multiclass_metrics,
    )
else:
    from split_data import SEED
    from text_features import clean_review
    from train_imdb_transformer import (
        MODEL_NAME as TOKENIZER_NAME,
        _build_splits_with_fallback,
        _compute_metrics,
        _deduplicate_cleaned_splits,
        _seed_everything,
    )
    from run_banking77_experiment import (
        IntentDataset,
        _load_and_split_banking77,
        _multiclass_metrics,
    )


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output"

# Small Transformer architecture shared by both datasets
MODEL_DIMS = {
    "d_model": 128,
    "n_heads": 4,
    "n_layers": 2,
    "ff_dim": 256,
    "dropout": 0.1,
}

# Training settings per dataset. A from-scratch model needs a higher learning
# rate than fine-tuning; BANKING77 is small, so it gets more epochs.
TRAIN_CONFIGS = {
    "imdb": {"max_length": 384, "batch_size": 64, "epochs": 8, "learning_rate": 3e-4},
    "banking77": {"max_length": 96, "batch_size": 32, "epochs": 30, "learning_rate": 5e-4},
}
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

# Metric used to pick the best epoch, and metrics shown in the comparison table
SELECTION_METRIC = {"imdb": "f1", "banking77": "macro_f1"}
COMPARISON_METRICS = {
    "imdb": ("accuracy", "f1", "roc_auc", "log_loss"),
    "banking77": ("accuracy", "macro_f1", "log_loss"),
}

# Subset sizes for `--quick` smoke tests
QUICK_SIZES = {"train": 512, "val": 256, "test": 512}


class ScratchTransformerClassifier(nn.Module):
    """Small Transformer encoder classifier with randomly initialized weights."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        max_length: int,
        pad_id: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        ff_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(max_length, d_model)
        self.embedding_dropout = nn.Dropout(dropout)
        block = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(block, num_layers=n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.embedding_dropout(x)

        # True marks padding positions that attention must ignore
        x = self.encoder(x, src_key_padding_mask=attention_mask == 0)
        x = self.final_norm(x).float()

        # Average only over real (non-padding) tokens
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.classifier(pooled)


def _prepare_imdb() -> dict:
    """Return cleaned, deduplicated IMDb splits identical to the DistilBERT run."""
    splits, test_texts, test_labels = _build_splits_with_fallback()
    train_clean = [clean_review(t) for t in splits.train.texts]
    val_clean = [clean_review(t) for t in splits.validation.texts]
    test_clean = [clean_review(t) for t in test_texts]

    train_texts, train_labels, val_texts, val_labels, _ = _deduplicate_cleaned_splits(
        train_clean, splits.train.labels, val_clean, splits.validation.labels
    )
    return {
        "num_classes": 2,
        "train_texts": train_texts,
        "train_labels": np.asarray(train_labels, dtype=int),
        "val_texts": val_texts,
        "val_labels": np.asarray(val_labels, dtype=int),
        "test_texts": test_clean,
        "test_labels": np.asarray(test_labels, dtype=int),
    }


def _prepare_banking77() -> dict:
    """Return cleaned BANKING77 splits identical to the baseline/DistilBERT run."""
    data = _load_and_split_banking77()
    return {
        "num_classes": data["num_classes"],
        "train_texts": [clean_review(t) for t in data["train_texts"]],
        "train_labels": data["train_labels"],
        "val_texts": [clean_review(t) for t in data["val_texts"]],
        "val_labels": data["val_labels"],
        "test_texts": [clean_review(t) for t in data["test_texts"]],
        "test_labels": data["test_labels"],
    }


def _take_random_subset(texts: list[str], labels: np.ndarray, size: int, seed: int) -> tuple[list[str], np.ndarray]:
    """Return a seeded random subset (used only by `--quick` smoke tests)."""
    if size >= len(texts):
        return texts, labels
    idx = np.random.default_rng(seed).choice(len(texts), size=size, replace=False)
    return [texts[i] for i in idx], labels[idx]


def _compute_dataset_metrics(dataset: str, y_true: np.ndarray, probs: np.ndarray, num_classes: int) -> dict:
    """Use the same metric functions as the DistilBERT scripts for a fair comparison."""
    if dataset == "imdb":
        return _compute_metrics(y_true, probs[:, 1])
    return _multiclass_metrics(y_true, probs, list(range(num_classes)))


@torch.no_grad()
def _predict_class_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> np.ndarray:
    """Return predicted class probabilities with shape (rows, num_classes)."""
    model.eval()
    chunks = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
            logits = model(input_ids, attention_mask)
        chunks.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _load_reference_results(dataset: str) -> list[tuple[str, dict]]:
    """Read saved baseline and fine-tuned DistilBERT test metrics, if present."""

    def read_json(name: str) -> dict | None:
        path = OUTPUT_DIR / name
        return json.loads(path.read_text()) if path.exists() else None

    refs: list[tuple[str, dict]] = []
    if dataset == "imdb":
        baseline = read_json("final_test_results.json")
        if baseline:
            refs.append(("TF-IDF + logistic regression (baseline)", baseline["test_metrics"]))
        distilbert = read_json("week5_imdb_transformer_comparison.json")
        if distilbert:
            refs.append(("DistilBERT (pre-trained, fine-tuned)", distilbert["transformer_test_metrics"]))
    else:
        results = read_json("week5_banking77_results.json")
        if results:
            refs.append(("TF-IDF + logistic regression (baseline)", results["baseline"]["test_metrics"]))
            refs.append(("DistilBERT (pre-trained, fine-tuned)", results["transformer"]["test_metrics"]))
    return refs


def _plot_training_curves(history: list[dict], dataset: str, select_key: str, suffix: str) -> None:
    """Plot training loss and the validation selection metric per epoch."""
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)

    axes[0].plot(epochs, [r["train_loss"] for r in history], "o-", color="#386CB0", linewidth=2)
    axes[0].set(xlabel="Epoch", ylabel="Training loss", title=f"{dataset}: from-scratch training loss")

    axes[1].plot(epochs, [r[f"val_{select_key}"] for r in history], "o-", color="#E69F00", linewidth=2)
    axes[1].set(xlabel="Epoch", ylabel=f"Validation {select_key}", title=f"{dataset}: from-scratch validation {select_key}")

    for ax in axes:
        ax.grid(color="0.88", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(
        OUTPUT_DIR / f"week5_scratch_transformer_{dataset}_curves{suffix}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def _save_comparison(dataset: str, rows: list[dict], suffix: str) -> None:
    """Save the baseline vs. from-scratch vs. pre-trained table and bar chart."""
    keys = COMPARISON_METRICS[dataset]
    with (OUTPUT_DIR / f"week5_scratch_vs_pretrained_{dataset}{suffix}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", *keys], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({"model": row["model"], **{k: round(row["metrics"][k], 4) for k in keys}})

    # Bar chart of the score metrics only (log loss is on a different scale)
    score_keys = [k for k in keys if k != "log_loss"]
    colors = ["#386CB0", "#7FC97F", "#E69F00"]
    x = np.arange(len(score_keys))
    width = 0.8 / len(rows)
    fig, ax = plt.subplots(figsize=(7.6, 4.4), constrained_layout=True)
    for i, row in enumerate(rows):
        ax.bar(
            x + (i - (len(rows) - 1) / 2) * width,
            [row["metrics"][k] for k in score_keys],
            width,
            label=row["model"],
            color=colors[i % len(colors)],
        )
    ax.set_xticks(x, [f"Test {k}" for k in score_keys])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"{dataset}: baseline vs. from-scratch vs. pre-trained Transformer")
    ax.grid(axis="y", color="0.88", linewidth=0.7)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(
        OUTPUT_DIR / f"week5_scratch_vs_pretrained_{dataset}{suffix}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=sorted(TRAIN_CONFIGS), required=True)
    parser.add_argument("--quick", action="store_true", help="Smoke test on small subsets for 1 epoch")
    args = parser.parse_args()

    dataset = args.dataset
    config = dict(TRAIN_CONFIGS[dataset])
    if args.quick:
        config["epochs"] = 1
    suffix = "_quick" if args.quick else ""
    select_key = SELECTION_METRIC[dataset]

    _seed_everything(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    data = _prepare_imdb() if dataset == "imdb" else _prepare_banking77()
    if args.quick:
        for split in ("train", "val", "test"):
            data[f"{split}_texts"], data[f"{split}_labels"] = _take_random_subset(
                data[f"{split}_texts"], data[f"{split}_labels"], QUICK_SIZES[split], SEED
            )
    num_classes = data["num_classes"]

    # Only the tokenizer is reused; the model below starts from random weights
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    def make_loader(split: str, shuffle: bool, with_labels: bool) -> DataLoader:
        encodings = tokenizer(
            data[f"{split}_texts"],
            truncation=True,
            padding="max_length",
            max_length=config["max_length"],
        )
        labels = data[f"{split}_labels"] if with_labels else None
        return DataLoader(
            IntentDataset(encodings, labels),
            batch_size=config["batch_size"] if shuffle else config["batch_size"] * 2,
            shuffle=shuffle,
            num_workers=2 if torch.cuda.is_available() else 0,
            pin_memory=torch.cuda.is_available(),
        )

    train_loader = make_loader("train", shuffle=True, with_labels=True)
    val_loader = make_loader("val", shuffle=False, with_labels=False)
    test_loader = make_loader("test", shuffle=False, with_labels=False)

    model = ScratchTransformerClassifier(
        vocab_size=tokenizer.vocab_size,
        num_classes=num_classes,
        max_length=config["max_length"],
        pad_id=tokenizer.pad_token_id,
        **MODEL_DIMS,
    ).to(device)
    num_parameters = int(sum(p.numel() for p in model.parameters()))
    print(f"[{dataset}] from-scratch Transformer with {num_parameters:,} trainable weights on {device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()

    best_score = -1.0
    best_state = None
    history: list[dict] = []
    t_start = time.perf_counter()

    for epoch in range(1, config["epochs"] + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                logits = model(input_ids, attention_mask)
            loss = loss_fn(logits.float(), labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.detach().cpu()) * len(labels)

        train_loss = running_loss / len(data["train_labels"])
        val_probs = _predict_class_probs(model, val_loader, device, use_amp)
        val_metrics = _compute_dataset_metrics(dataset, data["val_labels"], val_probs, num_classes)

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            **{f"val_{k}": round(v, 4) for k, v in val_metrics.items()},
            "epoch_seconds": round(time.perf_counter() - t0, 2),
        }
        history.append(row)
        print(
            f"[{dataset}] Epoch {epoch}/{config['epochs']} | train_loss={train_loss:.4f} | "
            f"val_{select_key}={val_metrics[select_key]:.4f} | val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_metrics[select_key] > best_score:
            best_score = val_metrics[select_key]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = round(time.perf_counter() - t_start, 2)

    # Evaluate the best validation epoch once on the official test set
    assert best_state is not None
    model.load_state_dict(best_state)
    test_probs = _predict_class_probs(model, test_loader, device, use_amp)
    test_metrics = _compute_dataset_metrics(dataset, data["test_labels"], test_probs, num_classes)
    best_epoch_row = max(history, key=lambda r: r[f"val_{select_key}"])

    comparison_rows = [{"model": name, "metrics": metrics} for name, metrics in _load_reference_results(dataset)]
    comparison_rows.insert(
        min(1, len(comparison_rows)),
        {"model": "Small Transformer (from scratch)", "metrics": test_metrics},
    )

    _plot_training_curves(history, dataset, select_key, suffix)
    _save_comparison(dataset, comparison_rows, suffix)

    summary = {
        "dataset": dataset,
        "quick_smoke_test": args.quick,
        "device": str(device),
        "seed": SEED,
        "tokenizer": f"{TOKENIZER_NAME} (vocabulary only; no pre-trained weights)",
        "architecture": MODEL_DIMS,
        "num_trainable_weights": num_parameters,
        "training_config": {**config, "weight_decay": WEIGHT_DECAY, "warmup_ratio": WARMUP_RATIO},
        "rows": {split: len(data[f"{split}_labels"]) for split in ("train", "val", "test")},
        "training_wall_seconds": train_seconds,
        "selection_metric": f"validation {select_key}",
        "best_validation_epoch": best_epoch_row,
        "validation_history": history,
        "test_metrics": test_metrics,
        "comparison_test_metrics": comparison_rows,
    }
    (OUTPUT_DIR / f"week5_scratch_transformer_{dataset}{suffix}.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
