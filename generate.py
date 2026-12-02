"""Sample text from a trained character model.

Temperature, top-k, and top-p are applied to the logits of the final linear
layer. Greedy decoding is argmax and does not use temperature.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE

from model import build_model
from preprocess import DEFAULT_OUTPUT, download_corpus, load_vocab

ROOT = Path(__file__).resolve().parent


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(
        checkpoint["cell"],
        checkpoint["vocab_size"],
        checkpoint["embed_dim"],
        checkpoint["hidden_size"],
        checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def sample_token(logits, temperature, top_k, top_p):
    """logits: (vocab,). Returns one integer id."""
    if temperature <= 0:
        return int(torch.argmax(logits).item())
    scores = logits / temperature
    if top_k is not None and top_k > 0:
        limit = min(top_k, scores.numel())
        cutoff = torch.topk(scores, limit).values[-1]
        scores = scores.masked_fill(scores < cutoff, float("-inf"))
    if top_p is not None and 0 < top_p < 1:
        ordered, indices = torch.sort(scores, descending=True)
        probabilities = torch.softmax(ordered, dim=-1)
        cumulative = torch.cumsum(probabilities, dim=-1)
        remove = cumulative - probabilities > top_p
        ordered = ordered.masked_fill(remove, float("-inf"))
        scores = torch.full_like(scores, float("-inf"))
        scores.scatter_(0, indices, ordered)
    probabilities = torch.softmax(scores, dim=-1)
    return int(torch.multinomial(probabilities, num_samples=1).item())


@torch.no_grad()
def generate(model, seed, char2idx, idx2char, device, length, temperature, top_k, top_p):
    ids = [char2idx[character] for character in seed if character in char2idx]
    if not ids:
        raise ValueError("The seed has no characters from the vocabulary.")
    hidden = None
    for token in ids[:-1]:
        _, hidden = model(torch.tensor([[token]], device=device), hidden)
    next_logits, hidden = model(torch.tensor([[ids[-1]]], device=device), hidden)
    produced = []
    logits = next_logits[0]
    for _ in range(length):
        token = sample_token(logits, temperature, top_k, top_p)
        produced.append(token)
        logits, hidden = model(torch.tensor([[token]], device=device), hidden)
        logits = logits[0]
    return "".join(idx2char[token] for token in produced)


def seed_phrases(text, count, width=40):
    gap = max(len(text) // (count + 1), width + 1)
    phrases = []
    for index in range(count):
        start = min(index * gap, len(text) - width)
        phrases.append(text[start : start + width].replace("\n", " "))
    return phrases


def write_samples(path, sections):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for title, blocks in sections:
            handle.write(f"\n{'=' * 72}\n{title}\n{'=' * 72}\n")
            for block in blocks:
                handle.write(f"\n--- {block['label']} ---\n")
                handle.write(f"Seed: {block['seed']}\n")
                handle.write(block["text"] + "\n")


def character_counts(text):
    counts = {}
    for character in text:
        counts[character] = counts.get(character, 0) + 1
    return counts


def plot_character_comparison(original, generated, path):
    original_counts = character_counts(original)
    generated_counts = character_counts(generated)
    # Compare the most common original characters so the axis stays readable.
    ranked = sorted(original_counts, key=original_counts.get, reverse=True)[:40]
    original_total = max(len(original), 1)
    generated_total = max(len(generated), 1)
    x = np.arange(len(ranked))
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(x - 0.2, [original_counts[c] / original_total for c in ranked], width=0.4, label="Original")
    ax.bar(x + 0.2, [generated_counts.get(c, 0) / generated_total for c in ranked], width=0.4, label="Generated")
    ax.set_xticks(x, [repr(c)[1:-1] for c in ranked], rotation=90, fontsize=7)
    ax.set_ylabel("Relative frequency")
    ax.set_title("Character frequency: original corpus vs generated text")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def diversity(text):
    if len(text) < 2:
        return 0.0
    bigrams = [text[i : i + 2] for i in range(len(text) - 1)]
    return len(set(bigrams)) / len(bigrams)


@torch.no_grad()
def mean_nll(model, text, char2idx, device, seq_len):
    ids = [char2idx[character] for character in text if character in char2idx]
    if len(ids) <= seq_len:
        return float("nan")
    losses = []
    for start in range(0, len(ids) - seq_len, seq_len):
        window = torch.tensor([ids[start : start + seq_len]], device=device)
        target = torch.tensor([ids[start + seq_len]], device=device)
        logits, _ = model(window)
        losses.append(F.cross_entropy(logits, target).item())
    return float(np.mean(losses)) if losses else float("nan")


def plot_temperature(rows, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter([row["nll"] for row in rows], [row["diversity"] for row in rows], color="#4C78A8")
    for row in rows:
        ax.annotate(str(row["temperature"]), (row["nll"], row["diversity"]))
    ax.set_xlabel("Mean next-character loss (lower is closer to the model)")
    ax.set_ylabel("Unique-bigram ratio")
    ax.set_title("Temperature: model loss vs diversity")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def hidden_states(model, ids, device, seq_len, limit):
    states = []
    labels = []
    starts = range(0, max(len(ids) - seq_len - 1, 0), seq_len)
    for start in list(starts)[:limit]:
        window = torch.tensor(ids[start : start + seq_len], device=device).unsqueeze(0)
        _, hidden = model(window)
        # LSTM state is (h, c). GRU state is h. Use the top-layer hidden vector.
        state = hidden[1]
        vector = state[0][-1] if isinstance(state, tuple) else state[-1]
        states.append(vector.squeeze(0).cpu().numpy())
        labels.append(int(ids[start + seq_len]))
    return np.asarray(states), np.asarray(labels)


def plot_tsne(states, labels, path):
    if len(states) < 5:
        return
    perplexity = min(30, len(states) - 1)
    embedded = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=42).fit_transform(states)
    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(embedded[:, 0], embedded[:, 1], c=labels, cmap="tab20", s=12)
    ax.set_title("t-SNE of the final recurrent hidden state")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    fig.colorbar(scatter, ax=ax, label="Next-character id")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    char2idx, idx2char = load_vocab(args.vocab)
    corpus = download_corpus()
    phrases = seed_phrases(corpus, args.samples)
    sections = []
    combined = []
    temperature_rows = []

    for temperature in args.temperatures:
        blocks = []
        for index, seed in enumerate(phrases, start=1):
            text = generate(model, seed, char2idx, idx2char, device, args.length, temperature, None, None)
            blocks.append({"label": f"sample {index}", "seed": seed, "text": text})
            combined.append(text)
        sections.append((f"Temperature {temperature}", blocks))
        probe = blocks[0]["text"]
        temperature_rows.append(
            {
                "temperature": temperature,
                "diversity": diversity(probe),
                "nll": mean_nll(model, probe, char2idx, device, checkpoint["seq_len"]),
            }
        )

    comparison = []
    strategies = [
        ("greedy", 0.0, None, None),
        ("temperature 0.5", 0.5, None, None),
        ("temperature 1.0", 1.0, None, None),
        ("top-k 5", 1.0, 5, None),
        ("top-k 10", 1.0, 10, None),
        ("top-p 0.9", 1.0, None, 0.9),
    ]
    seed = phrases[0]
    for label, temperature, top_k, top_p in strategies:
        text = generate(model, seed, char2idx, idx2char, device, args.length, temperature, top_k, top_p)
        comparison.append({"label": label, "seed": seed, "text": text})
    sections.append(("Sampling strategy comparison (same seed)", comparison))

    sample_path = args.output_dir / "generated_samples.txt"
    write_samples(sample_path, sections)
    plot_character_comparison(corpus, "\n".join(combined), args.output_dir / "character_distribution.png")
    plot_temperature(temperature_rows, args.output_dir / "temperature_comparison.png")

    encoded = [char2idx[character] for character in corpus[:50000]]
    states, labels = hidden_states(model, np.asarray(encoded), device, checkpoint["seq_len"], args.tsne_points)
    plot_tsne(states, labels, args.output_dir / "hidden_tsne.png")
    print(f"Wrote {sample_path}")


def interactive(args):
    device = resolve_device(args.device)
    model, _ = load_checkpoint(args.checkpoint, device)
    char2idx, idx2char = load_vocab(args.vocab)
    print("Enter a seed and a length. Blank seed exits.")
    while True:
        seed = input("Seed: ")
        if not seed.strip():
            break
        length_text = input("Length [500]: ").strip()
        length = int(length_text) if length_text else 500
        temperature_text = input("Temperature [1.0]: ").strip()
        temperature = float(temperature_text) if temperature_text else 1.0
        print(generate(model, seed, char2idx, idx2char, device, length, temperature, None, None))


def parse_args():
    parser = argparse.ArgumentParser(description="Generate text from a trained character RNN.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, default=DEFAULT_OUTPUT / "vocab.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--length", type=int, default=500)
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.5, 1.0, 1.2])
    parser.add_argument("--tsne-points", type=int, default=400)
    parser.add_argument("--interactive", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.interactive:
        interactive(arguments)
    else:
        run(arguments)
