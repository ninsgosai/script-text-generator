# Script Text Generator

This report is an AI-assisted reference. It is not a claim that a course plagiarism or AI restriction is satisfied. Every measurement below is taken from the history files, the epoch-30 checkpoints, or `outputs/generated_samples.txt`.

## 1. Architecture

The model predicts the next character from a window of earlier characters. The corpus is the tiny Shakespeare file, about one megabyte of plays and sonnets, downloaded by the preprocessing script and kept outside this folder.

Characters are the tokens. The vocabulary is the set of characters that occur in the file, including the newline and the space. Each character receives a stable integer id. An embedding of size 128 then maps that id to a learned vector. The embedding is trained with the rest of the network. It is not a one-hot layer. One-hot inputs would be a separate matrix multiply of the same rank. Integer ids plus cross-entropy are the same classification problem with less memory.

The required stack is two recurrent layers. The first LSTM has 256 units and returns every time step. Dropout with probability 0.3 is applied to that sequence. The second LSTM also has 256 units and returns only its last step. A linear layer maps that 256-dimensional vector to one logit per vocabulary character. The training loss is cross-entropy. In PyTorch that loss applies the log-softmax, so the network does not contain a separate softmax. The target for a window is the character immediately after the window, which is the input shifted forward by one position. A full sequence of targets would need a linear layer at every time step. The stated architecture has one classifier after the second LSTM, so each window contributes one class label.

The comparison model replaces both LSTM cells with GRU cells and keeps the embedding size, the hidden size, and the dropout rate. That is the enhancement used for the LSTM-versus-GRU experiment. Bidirectional encoding was not used. A backward pass can see future characters inside the window, which is appropriate for tagging and is the wrong direction for left-to-right generation.

The 90/10 split is a cut in the raw text, not a shuffle of windows. With a stride of 3, neighboring windows share 97 characters. Shuffling them would put nearly the same passage in both splits. The first 90 percent of the file is the training text. The last 10 percent is the validation text. Windows are built inside each piece.

## 2. Training

The optimizer is Adam with learning rate 0.001. The batch size is 128. Gradients are clipped to a global norm of 5 before the optimizer step. Clipping limits a single exploding step. It does not by itself stop overfitting.

The main runs are 30 epochs. A checkpoint is written every 5 epochs, including epochs 10, 20, and 30, plus a final file that copies the epoch-30 weights. The script does not restore the epoch with the lowest validation loss. Generation uses `outputs/checkpoints/lstm_seq100_final.pt`, which is epoch 30. Every 5 epochs the script appends a short greedy continuation. Perplexity is the exponential of the mean cross-entropy. A validation loss below 1.5 would be perplexity below about 4.48. A loss below 1.2 would be perplexity below about 3.32. Those course targets were not met.

The corpus has 1,115,394 characters and 65 vocabulary symbols. The 100-character LSTM sees 334,585 training windows and 37,147 validation windows. It has 946,625 trainable parameters. Its lowest validation loss is 1.5510 at epoch 9, which is perplexity 4.716. The epoch-30 checkpoint has validation loss 1.6247 and perplexity 5.077. Training loss at epoch 30 is 1.1945. The validation loss fell through epoch 9 and then rose while training loss kept falling.

The first saved preview is epoch 5. It already has speaker names (`First Citizen`, `CAMILLO`) and line breaks, so it is not a random character string. The line "I will not shall be seem the straight the strange" is not grammatical, and "the world" repeats. Epoch 15 is the first saved preview with a question shape (`BRUTUS: What says he...`), and that question is copied three times. The epoch-30 preview still repeats "And then the matter of the sense the state".

Sequence length is an experiment, not a second architecture. The same LSTM is trained with windows of 50, 100, and 200 characters. Mean epoch time from `epoch_time_seconds` is 72.1 seconds at length 50, 187.6 seconds at length 100, and 633.2 seconds at length 200. The lowest validation perplexity is 4.802 at epoch 9 for length 50, 4.716 at epoch 9 for length 100, and 4.770 at epoch 8 for length 200. The epoch-30 validation perplexities are 5.118, 5.077, and 5.084. A longer window did not produce a lower final validation loss. All three runs overfit after about epoch 8 or 9.

## 3. What the generated text can show

Generation starts from a real span of the corpus, then draws the next id from the classifier. Temperature divides the logits before the softmax. Values below 1 make the largest logit more dominant. Values above 1 flatten the distribution. Top-k keeps only the k largest logits. Top-p keeps the smallest set of logits whose probabilities sum to at least p. Greedy decoding is argmax and is the baseline for the strategy comparison.

`generate.py` wrote 10 continuations of 500 characters at temperatures 0.5, 1.0, and 1.2, then one shared seed decoded with greedy, temperature 0.5, temperature 1.0, top-k 5, top-k 10, and top-p 0.9. The checkpoint is the epoch-30 LSTM, not the epoch-9 weights. Notes from `outputs/generated_samples.txt`:

- Temperature 0.5 is the most readable of the three. Its first sample keeps speaker labels and mostly recognizable words (`MENENIUS`, `GLOUCESTER`, `LUCIO`), with some invented forms such as "sensigal" and "rosse". Temperature 1.0 adds more non-words ("cractor", "pelumpure", "tinler"). Temperature 1.2 is mostly fragments such as "melk", "encorturo", and "phrilding".
- Greedy decoding repeats one line: "And then the matter of the sense the state". The same loop is in the epoch-30 training preview. "the state" and "the sea" are the phrases the low-temperature samples return to.
- The common error is a word that is not English, followed by a reply that does not answer the previous speech. Names such as "Dessell" appear as if they were speakers.
- The file has apostrophes in contractions such as "'tis" and "e'er". It has no double-quote character. No sample opens a quotation and later closes it.

The character chart compares relative frequencies. A model that has only learned the alphabet will match common letters and still fail at names. The t-SNE plot is the last hidden state of the second recurrent layer, colored by the id of the following character. Clusters there mean the state separates some next characters. Overlap means those characters share a context the 256-dimensional state is not pulling apart.

The temperature scatter uses two defined measurements on the first 500-character sample at each temperature. Diversity is the fraction of character bigrams that are unique inside that sample. The horizontal axis is the model's own next-character loss: one cross-entropy every 100 characters, then the mean, which is the same scoring the network was trained with. Temperature 0.5 has diversity 0.4128 and loss 0.1293. Temperature 1.0 has diversity 0.5130 and loss 0.4947. Temperature 1.2 has diversity 0.4699 and loss 1.9199. Loss rises with temperature. Diversity is higher at 1.0 than at 0.5. The 1.2 sample is not more diverse than the 1.0 sample.

## 4. LSTM and GRU

Both models see the same split, the same window, and the same optimizer. The GRU has fewer gates, so a step is cheaper, and it may forget a long window sooner. The comparison is the pair of validation curves, not a claim made before those curves exist.

The GRU has 716,225 trainable parameters. Its lowest validation loss is 1.6037 at epoch 9, perplexity 4.972. At epoch 30 the validation loss is 1.6702 and the perplexity is 5.313. The 100-character LSTM is lower on both the best epoch (perplexity 4.716) and the final epoch (perplexity 5.077). The median epoch time is 182.1 seconds for that LSTM and 123.3 seconds for the GRU. GRU epoch 29 lasted 3803 seconds because the machine paused; that one row pulls the GRU mean up to 269.3 seconds. Leaving it out, the mean of the other 29 GRU epochs is 147.5 seconds. The LSTM mean over all 30 epochs is 187.6 seconds. On this split and budget the LSTM has the better validation perplexity and the GRU has the shorter steady epoch.

## 5. Limits

A two-layer network with one loss per window learns local spelling and some names before it learns a scene. Stride 3 revisits almost the same text, which helps optimization and also means the number of windows is not the number of distinct passages. Dropout is only between the two recurrent layers. There is no dropout on the embedding or the classifier. Attention, a word-level model, and a web demo are not part of this run.

Length 200 did not keep reducing validation loss, so a longer window is not the next change supported by these curves. The validation loss rises after epoch 8 or 9 in every run, which is the reason to lower the learning rate or stop at the best validation epoch. The saved weights are epoch 30, so the generated samples are past that point. Top-p 0.9 still produces non-words ("contrive" is real, "mourted", "chuld", and "speel" are not) and does not close a quotation. Greedy decoding is the strategy that copies one line. Temperature 0.5 is the strategy that stays closest to readable verse in the saved file.
