# Script Text Generator

This project trains a character-level recurrent network on a Shakespeare corpus and generates text with temperature, top-k, and top-p sampling. Training uses the GPU only when you ask for it. Do not start a CUDA run while another process is already using the GPU.

## Setup

Python 3.10 or newer. From this folder:

```bash
pip install -r requirements.txt
```

## Dataset

The corpus is the tiny Shakespeare collection used by char-rnn: about 1 MB of plays and sonnets.

Source: https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt

`preprocess.py` downloads it to `~/.cache/shakespeare/input.txt`. The file is not stored in this folder and must not be added to the ZIP.

## Preprocess

```bash
python preprocess.py
```

This writes `outputs/vocab.json`, `outputs/corpus_stats.json`, and `outputs/character_frequency.png`. It prints the character count, vocabulary size, and the number of train and validation windows.

## Train

The required model is a two-layer LSTM. The GRU run is the comparison model. Both use embedding size 128, hidden size 256, and dropout 0.3.

Wait until the GPU is free, then:

```bash
python train.py --model lstm --seq-len 100 --epochs 30 --batch-size 128 --device cuda
python train.py --model gru --seq-len 100 --epochs 30 --batch-size 128 --device cuda
```

Sequence-length comparison, after the 100-character LSTM exists:

```bash
python train.py --model lstm --seq-len 50 --epochs 30 --device cuda
python train.py --model lstm --seq-len 200 --epochs 30 --device cuda
```

Force the CPU with `--device cpu`. `--device auto` uses CUDA when it is available, which will compete with any job already on the GPU.

Checkpoints are saved every 5 epochs under `outputs/checkpoints/`, including epoch 10, 20, 30, and `*_final.pt` when training runs for 30 epochs. Each run writes its own history file, for example `outputs/lstm_seq100_training_history.csv`.

## Generate

```bash
python generate.py --checkpoint outputs/checkpoints/lstm_seq100_final.pt
```

That writes:

- `outputs/generated_samples.txt` — 10 samples at temperatures 0.5, 1.0, and 1.2, then one seed compared across greedy, temperature, top-k, and top-p
- `outputs/character_distribution.png`
- `outputs/temperature_comparison.png`
- `outputs/hidden_tsne.png`

Each sample is 500 characters. Interactive continuation:

```bash
python generate.py --checkpoint outputs/checkpoints/lstm_seq100_final.pt --interactive
```

## Notebook

```bash
jupyter notebook experiments.ipynb
```

The notebook reads files that preprocessing, training, and generation have already written. It does not start a fit.

## Outputs

| File | Contents |
| --- | --- |
| `outputs/vocab.json` | `char2idx` and `idx2char` |
| `outputs/corpus_stats.json` | Character counts and vocabulary size |
| `outputs/character_frequency.png` | Corpus character counts |
| `outputs/lstm_seq100_loss_curves.png` | Train and validation loss |
| `outputs/lstm_seq100_perplexity.png` | Perplexity |
| `outputs/lstm_seq100_training_history.csv` | Epoch log |
| `outputs/checkpoints/` | Weights at every 5th epoch and the final epoch |
| `outputs/generated_samples.txt` | Temperature samples and the strategy comparison |
| `outputs/character_distribution.png` | Original vs generated character rates |
| `outputs/temperature_comparison.png` | Diversity against model loss |
| `outputs/hidden_tsne.png` | t-SNE of the final recurrent state |

GRU and other sequence lengths use the same pattern with `gru_seq100` or `lstm_seq50` in the file name.

## ZIP

Compress this folder after training and generation. Leave out `~/.cache/shakespeare` and `__pycache__`. The zip must stay under 50 MB, so it includes only the four epoch-30 files `lstm_seq100_final.pt`, `gru_seq100_final.pt`, `lstm_seq50_final.pt`, and `lstm_seq200_final.pt`. The every-5-epoch checkpoints stay in `outputs/checkpoints/` on disk and are not in the zip. Histories, figures, and `generated_samples.txt` are in the zip. There is no Google Drive link.

The finished CPU-or-GPU run on this machine used CUDA. The 100-character LSTM reached its lowest validation loss at epoch 9: 1.5510, perplexity 4.716. Epoch 30, which is the file `generate.py` loads, has validation loss 1.6247 and perplexity 5.077. The GRU's lowest validation perplexity is 4.972. The course targets of validation loss below 1.5 and below 1.2 were not met. Mean epoch time was 72.1 s, 187.6 s, and 633.2 s for LSTM windows of 50, 100, and 200 characters.
