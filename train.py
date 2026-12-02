"""Train a character-level LSTM or GRU on Shakespeare.

Checkpoints are written every 5 epochs, including epochs 10, 20, and 30 when
those epochs are reached, plus a final file. The corpus is read from the
cache created by preprocess.py. Pass --device cpu while another job is using
the GPU.
"""

import argparse
import csv
import math
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import build_model, count_parameters
from preprocess import DEFAULT_OUTPUT, SEED, NextCharDataset, prepare

ROOT = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def run_epoch(model, loader, criterion, optimizer, device, train, max_batches=None):
    model.train(train)
    total_loss = 0.0
    total = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for step, (inputs, targets) in enumerate(tqdm(loader, leave=False, desc="train" if train else "eval"), start=1):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits, _ = model(inputs)
            loss = criterion(logits, targets)
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
            total_loss += loss.item() * targets.size(0)
            total += targets.size(0)
            if max_batches is not None and step >= max_batches:
                break
    mean_loss = total_loss / max(total, 1)
    return mean_loss, math.exp(mean_loss)


@torch.no_grad()
def sample_preview(model, ids, idx2char, device, length=200):
    """Print a short continuation so progress is visible during training."""
    model.eval()
    seed = ids[:40].tolist()
    hidden = None
    generated = []
    for index, token in enumerate(seed):
        logits, hidden = model(torch.tensor([[token]], device=device), hidden)
        if index == len(seed) - 1:
            nxt = int(torch.argmax(logits, dim=-1).item())
            generated.append(nxt)
    for _ in range(length - 1):
        logits, hidden = model(torch.tensor([[generated[-1]]], device=device), hidden)
        nxt = int(torch.argmax(logits, dim=-1).item())
        generated.append(nxt)
    text = "".join(idx2char[token] for token in seed + generated)
    model.train()
    return text


def save_checkpoint(path, model, optimizer, epoch, args, vocab_size):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "cell": args.model,
            "seq_len": args.seq_len,
            "stride": args.stride,
            "embed_dim": args.embed_dim,
            "hidden_size": args.hidden_size,
            "dropout": args.dropout,
            "vocab_size": vocab_size,
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "optimizer": optimizer.state_dict(),
        },
        path,
    )


def plot_history(history, output_dir, stem):
    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [row["training_loss"] for row in history], label="Train")
    ax.plot(epochs, [row["validation_loss"] for row in history], label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy")
    ax.set_title("Training and validation loss")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}_loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [row["training_perplexity"] for row in history], label="Train")
    ax.plot(epochs, [row["validation_perplexity"] for row in history], label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Perplexity")
    ax.set_title("Perplexity")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}_perplexity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_history(path, history):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def fit(args):
    set_seed(args.seed)
    device = resolve_device(args.device)
    prepared = prepare(args.output_dir, args.seq_len, args.stride)
    vocab_size = prepared["stats"]["vocabulary_size"]
    model = build_model(args.model, vocab_size, args.embed_dim, args.hidden_size, args.dropout).to(device)
    print(model)
    print(f"Trainable parameters: {count_parameters(model):,}")
    print(f"Device: {device}")

    train_set = NextCharDataset(prepared["train_ids"], args.seq_len, args.stride)
    val_set = NextCharDataset(prepared["val_ids"], args.seq_len, args.stride)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    print(f"Train windows: {len(train_set)}  Validation windows: {len(val_set)}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    stem = f"{args.model}_seq{args.seq_len}"
    checkpoint_dir = args.output_dir / "checkpoints"
    history = []
    preview_path = args.output_dir / f"{stem}_samples_during_training.txt"
    preview_path.write_text("", encoding="utf-8")

    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        train_loss, train_ppl = run_epoch(
            model, train_loader, criterion, optimizer, device, True, args.max_batches
        )
        val_loss, val_ppl = run_epoch(
            model, val_loader, criterion, optimizer, device, False, args.max_batches
        )
        elapsed = time.perf_counter() - started
        history.append(
            {
                "epoch": epoch,
                "training_loss": train_loss,
                "validation_loss": val_loss,
                "training_perplexity": train_ppl,
                "validation_perplexity": val_ppl,
                "learning_rate": args.lr,
                "epoch_time_seconds": elapsed,
            }
        )
        write_history(args.output_dir / f"{stem}_training_history.csv", history)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} ppl {train_ppl:.3f} | "
            f"val loss {val_loss:.4f} ppl {val_ppl:.3f} | {elapsed:.1f}s",
            flush=True,
        )
        if epoch % 5 == 0 or epoch == args.epochs:
            preview = sample_preview(model, prepared["train_ids"], prepared["idx2char"], device)
            with preview_path.open("a", encoding="utf-8") as handle:
                handle.write(f"\n===== Epoch {epoch} =====\n{preview}\n")
            print(preview[:300].replace("\n", " "))
            name = f"{stem}_epoch{epoch:03d}.pt"
            save_checkpoint(checkpoint_dir / name, model, optimizer, epoch, args, vocab_size)
            if epoch == args.epochs:
                save_checkpoint(checkpoint_dir / f"{stem}_final.pt", model, optimizer, epoch, args, vocab_size)

    plot_history(history, args.output_dir, stem)
    print(f"History: {args.output_dir / f'{stem}_training_history.csv'}")
    print(f"Checkpoints: {checkpoint_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train a character-level RNN.")
    parser.add_argument("--model", choices=["lstm", "gru"], default="lstm")
    parser.add_argument("--seq-len", type=int, default=100)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-batches", type=int, default=None, help="Stop an epoch early. For a smoke test only.")
    return parser.parse_args()


if __name__ == "__main__":
    fit(parse_args())
