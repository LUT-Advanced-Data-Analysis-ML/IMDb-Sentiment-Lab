"""Study layer-wise fine-tuning and plot the Pareto frontier on IMDb.

1. Load the exact Week 3 IMDb train/validation/test splits (with local Parquet
   fallback to Hugging Face `stanfordnlp/imdb` on Colab) and clean reviews.
2. Deduplicate post-cleaning collisions across train/validation splits.
3. Fine-tune a pre-trained Transformer under layer-freezing regimes:
   - `head_only`: only classification head trainable
   - `bottom_1_block`: lowest Transformer block + head trainable
   - `top_1_block`: top Transformer block + head trainable
   - `bottom_2_blocks`: lowest 2 Transformer blocks + head trainable
   - `top_2_blocks`: top 2 Transformer blocks + head trainable
   - `full_network`: all model weights trainable
   Top and bottom variants train exactly the same number of weights, so they
   show which layers matter more for the same training budget.
4. Record exact `num_trained_weights`, training wall time, validation metrics,
   and final test classification accuracy for each regime.
5. Identify Pareto-optimal configurations (`num_trained_weights` vs.
   `classification_accuracy`) and save plots, CSV, and JSON to `output/`.
"""

import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

if __package__:
    from .split_data import SEED
    from .text_features import clean_review
    from .train_imdb_transformer import (
        MODEL_NAME,
        ReviewDataset,
        _build_splits_with_fallback,
        _deduplicate_cleaned_splits,
        _predict_probs,
        _seed_everything,
    )
else:
    from split_data import SEED
    from text_features import clean_review
    from train_imdb_transformer import (
        MODEL_NAME,
        ReviewDataset,
        _build_splits_with_fallback,
        _deduplicate_cleaned_splits,
        _predict_probs,
        _seed_everything,
    )


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output"
MAX_LENGTH = 256
BATCH_SIZE = 64 if torch.cuda.is_available() else 32
EPOCHS = 2
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
LAYER_CONFIGS = (
    "head_only",
    "bottom_1_block",
    "top_1_block",
    "bottom_2_blocks",
    "top_2_blocks",
    "full_network",
)
# Pairs that train the same number of weights in different places
TOP_BOTTOM_PAIRS = (
    ("top_1_block", "bottom_1_block"),
    ("top_2_blocks", "bottom_2_blocks"),
)


def _get_transformer_blocks(
    model: AutoModelForSequenceClassification,
) -> tuple[list[torch.nn.Module], str]:
    """Locate encoder/transformer layers across common Hugging Face backbones."""
    if hasattr(model, "distilbert") and hasattr(model.distilbert, "transformer"):
        return list(model.distilbert.transformer.layer), "distilbert"
    if hasattr(model, "bert") and hasattr(model.bert, "encoder"):
        return list(model.bert.encoder.layer), "bert"
    if hasattr(model, "roberta") and hasattr(model.roberta, "encoder"):
        return list(model.roberta.encoder.layer), "roberta"
    raise ValueError(f"Unsupported backbone architecture for layer slicing: {type(model).__name__}")


def _apply_layer_freezing(model: AutoModelForSequenceClassification, config_name: str) -> int:
    """Freeze/unfreeze parameters for `config_name` and return trainable weight count."""
    for param in model.parameters():
        param.requires_grad = False

    # Always unfreeze top-level classification head / pooler modules
    head_prefixes = ("classifier", "pre_classifier", "score", "pooler")
    for name, param in model.named_parameters():
        if any(name.startswith(prefix) or f".{prefix}" in name for prefix in head_prefixes):
            param.requires_grad = True

    blocks, arch = _get_transformer_blocks(model)
    num_blocks = len(blocks)

    if config_name == "head_only":
        pass
    elif config_name == "top_1_block":
        for param in blocks[-1].parameters():
            param.requires_grad = True
    elif config_name == "bottom_1_block":
        for param in blocks[0].parameters():
            param.requires_grad = True
    elif config_name == "bottom_2_blocks":
        k = min(2, num_blocks)
        for block in blocks[:k]:
            for param in block.parameters():
                param.requires_grad = True
    elif config_name == "top_2_blocks":
        k = min(2, num_blocks)
        for block in blocks[-k:]:
            for param in block.parameters():
                param.requires_grad = True
    elif config_name == "top_2_blocks_plus_emb":
        k = min(2, num_blocks)
        for block in blocks[-k:]:
            for param in block.parameters():
                param.requires_grad = True
        if arch == "distilbert" and hasattr(model.distilbert, "embeddings"):
            for param in model.distilbert.embeddings.parameters():
                param.requires_grad = True
        elif arch == "bert" and hasattr(model.bert, "embeddings"):
            for param in model.bert.embeddings.parameters():
                param.requires_grad = True
        elif arch == "roberta" and hasattr(model.roberta, "embeddings"):
            for param in model.roberta.embeddings.parameters():
                param.requires_grad = True
    elif config_name == "full_network":
        for param in model.parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"Unknown layer configuration: {config_name}")

    num_trained_weights = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(num_trained_weights)


def _eval_binary(y_true: np.ndarray, probs_pos: np.ndarray) -> dict[str, float]:
    """Compute classification accuracy, F1, and log loss."""
    preds = (probs_pos >= 0.5).astype(int)
    probs_2d = np.column_stack([1.0 - probs_pos, probs_pos])
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds, pos_label=1, zero_division=0)),
        "log_loss": float(log_loss(y_true, probs_2d, labels=[0, 1])),
    }


def _compute_pareto_flags(records: list[dict]) -> list[bool]:
    """Return boolean flags for Pareto optimality (fewer trained weights, higher test accuracy)."""
    sorted_by_weights = sorted(
        enumerate(records),
        key=lambda item: (item[1]["num_trained_weights"], -item[1]["test_accuracy"]),
    )
    pareto_indices: set[int] = set()
    best_acc_so_far = -1.0
    for orig_idx, rec in sorted_by_weights:
        acc = rec["test_accuracy"]
        if acc > best_acc_so_far + 1e-12:
            pareto_indices.add(orig_idx)
            best_acc_so_far = acc
    return [i in pareto_indices for i in range(len(records))]


def _plot_pareto_frontier(records: list[dict]) -> None:
    """Plot `num_trained_weights` vs. `test_accuracy` and highlight the Pareto frontier."""
    weights = np.asarray([r["num_trained_weights"] for r in records], dtype=float)
    accs = np.asarray([r["test_accuracy"] for r in records], dtype=float)
    is_pareto = np.asarray([r["is_pareto_optimal"] for r in records], dtype=bool)

    fig, ax = plt.subplots(figsize=(8.0, 5.0), constrained_layout=True)

    # Color = Pareto status; marker shape = where the trained blocks are
    for rec, w, a, p in zip(records, weights, accs, is_pareto):
        ax.scatter(
            w,
            a,
            s=95 if p else 75,
            marker="s" if rec["config"].startswith("bottom") else "o",
            color="#E69F00" if p else "#386CB0",
            edgecolors="black" if p else "none",
            linewidths=0.8,
            alpha=0.9,
            zorder=4 if p else 3,
        )

    pareto_pts = sorted(
        [(w, a) for w, a, p in zip(weights, accs, is_pareto) if p],
        key=lambda pair: pair[0],
    )
    if len(pareto_pts) >= 2:
        px = [p[0] for p in pareto_pts]
        py = [p[1] for p in pareto_pts]
        ax.plot(px, py, linestyle="--", color="#E69F00", linewidth=1.8, zorder=2)

    # Top/bottom pairs share an x position: put the lower point's label below
    # it and the higher point's label above it so they do not overlap.
    max_weights = max(r["num_trained_weights"] for r in records)
    for rec in records:
        same_x = [
            r for r in records
            if r is not rec and r["num_trained_weights"] == rec["num_trained_weights"]
        ]
        is_lower = any(r["test_accuracy"] > rec["test_accuracy"] for r in same_x)
        is_rightmost = rec["num_trained_weights"] == max_weights
        ax.annotate(
            f"{rec['config']} ({rec['test_accuracy']:.3f})",
            xy=(rec["num_trained_weights"], rec["test_accuracy"]),
            xytext=(-8 if is_rightmost else 8, -14 if is_lower else 7),
            textcoords="offset points",
            ha="right" if is_rightmost else "left",
            fontsize=8.5,
        )

    legend_handles = [
        Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor="#E69F00",
               markeredgecolor="black", label="Pareto-optimal"),
        Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="#386CB0",
               markeredgecolor="none", label="Not Pareto-optimal"),
        Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="white",
               markeredgecolor="0.3", label="Top blocks / head / full (circle)"),
        Line2D([], [], marker="s", linestyle="", markersize=8, markerfacecolor="white",
               markeredgecolor="0.3", label="Bottom blocks (square)"),
    ]

    ax.set_xscale("log")
    ax.set(
        xlabel="Number of trainable weights (log scale)",
        ylabel="Test classification accuracy",
        title=f"Layer fine-tuning Pareto frontier ({MODEL_NAME})",
    )
    ax.grid(True, which="major", color="0.88", linewidth=0.7)
    ax.legend(handles=legend_handles, loc="lower right", frameon=False, fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(
        OUTPUT_DIR / "week5_layer_pareto_frontier.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def _train_single_config(
    config_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    y_val: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
) -> dict:
    """Train one layer-freezing configuration, select by val F1, and test once."""
    _seed_everything(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)
    num_trained_weights = _apply_layer_freezing(model, config_name)
    total_weights = sum(p.numel() for p in model.parameters())

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * WARMUP_RATIO),
        num_training_steps=total_steps,
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_state_dict = None
    best_val_metrics = None
    best_epoch = 0

    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        val_probs = _predict_probs(model, val_loader, device, use_amp)
        val_m = _eval_binary(y_val, val_probs)
        if val_m["f1"] > best_val_f1:
            best_val_f1 = val_m["f1"]
            best_val_metrics = val_m
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed_sec = round(time.perf_counter() - t0, 2)
    assert best_state_dict is not None and best_val_metrics is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})

    test_probs = _predict_probs(model, test_loader, device, use_amp)
    test_m = _eval_binary(y_test, test_probs)

    print(
        f"[{config_name}] trained_weights={num_trained_weights:,}/{total_weights:,} "
        f"({100 * num_trained_weights / total_weights:.2f}%) | best_ep={best_epoch} | "
        f"val_acc={best_val_metrics['accuracy']:.4f} | test_acc={test_m['accuracy']:.4f} | "
        f"time={elapsed_sec}s"
    )

    return {
        "config": config_name,
        "num_trained_weights": num_trained_weights,
        "total_weights": int(total_weights),
        "trainable_fraction": round(float(num_trained_weights / total_weights), 6),
        "best_epoch": best_epoch,
        "train_seconds": elapsed_sec,
        "val_accuracy": round(best_val_metrics["accuracy"], 4),
        "val_f1": round(best_val_metrics["f1"], 4),
        "val_log_loss": round(best_val_metrics["log_loss"], 4),
        "test_accuracy": round(test_m["accuracy"], 4),
        "test_f1": round(test_m["f1"], 4),
        "test_log_loss": round(test_m["log_loss"], 4),
    }


def main() -> None:
    _seed_everything(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits, test_texts, test_labels = _build_splits_with_fallback()
    train_clean = [clean_review(t) for t in splits.train.texts]
    val_clean = [clean_review(t) for t in splits.validation.texts]
    test_clean = [clean_review(t) for t in test_texts]

    dedup_train_texts, dedup_train_labels, dedup_val_texts, dedup_val_labels, _ = (
        _deduplicate_cleaned_splits(
            train_clean,
            splits.train.labels,
            val_clean,
            splits.validation.labels,
        )
    )

    y_val = np.asarray(dedup_val_labels, dtype=int)
    y_test = np.asarray(test_labels, dtype=int)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_enc = tokenizer(
        dedup_train_texts, truncation=True, padding="max_length", max_length=MAX_LENGTH
    )
    val_enc = tokenizer(
        dedup_val_texts, truncation=True, padding="max_length", max_length=MAX_LENGTH
    )
    test_enc = tokenizer(
        test_clean, truncation=True, padding="max_length", max_length=MAX_LENGTH
    )

    num_workers = 2 if torch.cuda.is_available() else 0
    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        ReviewDataset(train_enc, dedup_train_labels),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        ReviewDataset(val_enc, dedup_val_labels),
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        ReviewDataset(test_enc),
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    records: list[dict] = []
    for cfg in LAYER_CONFIGS:
        rec = _train_single_config(
            config_name=cfg,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            y_val=y_val,
            y_test=y_test,
            device=device,
        )
        records.append(rec)

    pareto_flags = _compute_pareto_flags(records)
    for rec, flag in zip(records, pareto_flags, strict=True):
        rec["is_pareto_optimal"] = bool(flag)

    _plot_pareto_frontier(records)

    out_csv = OUTPUT_DIR / "week5_layer_finetuning_results.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

    by_config = {r["config"]: r for r in records}
    payload = {
        "model_name": MODEL_NAME,
        "device": str(device),
        "seed": SEED,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "epochs_per_config": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "results": records,
        "pareto_optimal_configs": [r["config"] for r in records if r["is_pareto_optimal"]],
        "top_minus_bottom_test_accuracy": {
            f"{top}_vs_{bottom}": round(by_config[top]["test_accuracy"] - by_config[bottom]["test_accuracy"], 4)
            for top, bottom in TOP_BOTTOM_PAIRS
            if top in by_config and bottom in by_config
        },
    }
    (OUTPUT_DIR / "week5_layer_finetuning.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()