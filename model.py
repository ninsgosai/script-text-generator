"""Character-level sequence models.

The basic network follows the required stack. The second recurrent layer
returns only its last step, and the linear layer emits logits. Cross-entropy
applies the log-softmax, so the module does not include a softmax.
"""

import torch.nn as nn


class CharRNN(nn.Module):
    """Two recurrent layers with embedding and a vocabulary classifier.

    cell is "lstm" or "gru". Both use the same widths so a comparison changes
    the cell rather than the capacity.
    """

    def __init__(self, vocab_size, cell="lstm", embed_dim=128, hidden_size=256, dropout=0.3):
        super().__init__()
        if cell not in ("lstm", "gru"):
            raise ValueError(f"Unsupported cell '{cell}'.")
        recurrent = nn.LSTM if cell == "lstm" else nn.GRU
        self.cell = cell
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_size = hidden_size
        self.dropout_p = dropout
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.rnn1 = recurrent(embed_dim, hidden_size, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.rnn2 = recurrent(hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, tokens, hidden=None):
        """tokens: (batch, time) integer ids.

        Returns logits for the character after the window, shaped
        (batch, vocab), and the recurrent state for continued generation.
        """
        embedded = self.embed(tokens)
        first_state = None if hidden is None else hidden[0]
        sequence, state1 = self.rnn1(embedded, first_state)
        sequence = self.drop(sequence)
        second_state = None if hidden is None else hidden[1]
        sequence, state2 = self.rnn2(sequence, second_state)
        logits = self.fc(sequence[:, -1, :])
        return logits, (state1, state2)


def build_model(cell, vocab_size, embed_dim=128, hidden_size=256, dropout=0.3):
    return CharRNN(vocab_size, cell=cell, embed_dim=embed_dim, hidden_size=hidden_size, dropout=dropout)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
