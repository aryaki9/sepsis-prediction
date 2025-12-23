# src/models.py
import torch
import torch.nn as nn

class LSTMClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, bidirectional=True, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout, bidirectional=bidirectional)
        mult = 2 if bidirectional else 1
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * mult, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        h = out[:, -1, :]
        return self.head(h).squeeze(-1)


class GRUClassifier(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=1, bidirectional=False, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout, bidirectional=bidirectional)
        mult = 2 if bidirectional else 1
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * mult, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        out, _ = self.gru(x)
        h = out[:, -1, :]
        return self.head(h).squeeze(-1)


class AttentionPool(nn.Module):
    """Simple additive attention over temporal dimension."""

    def __init__(self, hidden_size, attn_size=64, dropout=0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, attn_size),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.score = nn.Linear(attn_size, 1, bias=False)

    def forward(self, h):
        # h: (B, T, H)
        scores = self.score(self.proj(h)).squeeze(-1)  # (B, T)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # (B, T, 1)
        context = (h * weights).sum(dim=1)  # (B, H)
        return context, weights


class AttentiveRNNClassifier(nn.Module):
    """BiLSTM encoder with attention pooling for interpretability."""

    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.3):
        super().__init__()
        self.encoder = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        self.attn = AttentionPool(hidden_size * 2, attn_size=hidden_size, dropout=dropout)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x, return_attn=False):
        out, _ = self.encoder(x)  # (B, T, 2H)
        ctx, weights = self.attn(out)
        logits = self.head(ctx).squeeze(-1)
        if return_attn:
            return logits, weights
        return logits
