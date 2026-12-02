"""Download the Shakespeare corpus and build character sequences.

The text file is stored under the user cache, not in this project, so it is
not packed into the submission ZIP. Windows are cut from a 90/10 contiguous
split. A random split would leak, because a stride of 3 makes neighboring
windows almost the same text.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import urllib.request
from torch.utils.data import Dataset

DATA_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
CACHE_PATH = Path.home() / ".cache" / "shakespeare" / "input.txt"
ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "outputs"
SEQ_LEN = 100
STRIDE = 3
SEED = 42


def download_corpus(destination=CACHE_PATH, url=DATA_URL):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        urllib.request.urlretrieve(url, destination)
    return destination.read_text(encoding="utf-8")


def analyze_text(text):
    counts = Counter(text)
    return {
        "total_characters": len(text),
        "unique_characters": len(counts),
        "vocabulary_size": len(counts),
        "counts": counts,
    }


def build_vocab(text):
    characters = sorted(set(text))
    char2idx = {character: index for index, character in enumerate(characters)}
    return char2idx, characters


def save_vocab(path, char2idx, idx2char):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"char2idx": char2idx, "idx2char": idx2char}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_vocab(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    char2idx = payload["char2idx"]
    idx2char = payload["idx2char"]
    return char2idx, idx2char


def encode(text, char2idx):
    return np.asarray([char2idx[character] for character in text], dtype=np.int64)


def plot_character_frequency(counts, path, title):
    items = counts.most_common()
    labels = [repr(character)[1:-1] for character, _ in items]
    values = [count for _, count in items]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(range(len(labels)), values, color="#4C78A8")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_ylabel("Count")
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


class NextCharDataset(Dataset):
    """Input is seq_len characters. The target is the next character.

    The second recurrent layer in the specified model returns one vector, so
    each window has one class target. That target is the input shifted forward
    by one character.
    """

    def __init__(self, ids, seq_len, stride):
        self.ids = torch.as_tensor(ids, dtype=torch.long)
        self.seq_len = seq_len
        last = len(self.ids) - seq_len - 1
        self.starts = list(range(0, last + 1, stride))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        window = self.ids[start : start + self.seq_len + 1]
        return window[:-1], window[-1]


def split_ids(ids, train_fraction=0.9):
    cut = int(len(ids) * train_fraction)
    return ids[:cut], ids[cut:]


def prepare(output_dir=DEFAULT_OUTPUT, seq_len=SEQ_LEN, stride=STRIDE):
    text = download_corpus()
    stats = analyze_text(text)
    char2idx, idx2char = build_vocab(text)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_vocab(output_dir / "vocab.json", char2idx, idx2char)
    plot_character_frequency(
        stats["counts"],
        output_dir / "character_frequency.png",
        "Character frequency in the Shakespeare corpus",
    )
    summary = {
        "source": DATA_URL,
        "cache_path": str(CACHE_PATH),
        "total_characters": stats["total_characters"],
        "unique_characters": stats["unique_characters"],
        "vocabulary_size": stats["vocabulary_size"],
        "sequence_length": seq_len,
        "stride": stride,
        "train_fraction": 0.9,
    }
    (output_dir / "corpus_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ids = encode(text, char2idx)
    train_ids, val_ids = split_ids(ids)
    return {
        "text": text,
        "char2idx": char2idx,
        "idx2char": idx2char,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "stats": summary,
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare the Shakespeare character corpus.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--stride", type=int, default=STRIDE)
    args = parser.parse_args()
    prepared = prepare(args.output_dir, args.seq_len, args.stride)
    train_set = NextCharDataset(prepared["train_ids"], args.seq_len, args.stride)
    val_set = NextCharDataset(prepared["val_ids"], args.seq_len, args.stride)
    stats = prepared["stats"]
    print(f"Characters: {stats['total_characters']}")
    print(f"Vocabulary: {stats['vocabulary_size']}")
    print(f"Train windows: {len(train_set)}")
    print(f"Validation windows: {len(val_set)}")
    print(f"Wrote {args.output_dir / 'vocab.json'}")


if __name__ == "__main__":
    main()
