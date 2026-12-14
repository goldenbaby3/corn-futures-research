"""A single recurrent layer, with optional time attention."""
import copy

import numpy as np
import torch
from torch import nn


class CornLSTM(nn.Module):
    def __init__(self, inputs, attention=False, hidden=12):
        super().__init__()
        self.lstm = nn.LSTM(inputs, hidden, batch_first=True)
        self.output = nn.Sequential(nn.Dropout(.15), nn.Linear(hidden, 1))
        self.attention = attention
        if attention:
            self.score = nn.Sequential(nn.Linear(hidden, 8), nn.Tanh(), nn.Linear(8, 1))

    def forward(self, x):
        states, _ = self.lstm(x)
        if self.attention:
            weights = self.score(states).softmax(dim=1)
            summary = (states * weights).sum(dim=1)
        else:
            summary, weights = states[:, -1], None
        return self.output(summary).squeeze(-1), weights


def select_inputs(kind, groups, x):
    if kind == "LSTM":
        return x[:, :, :len(groups["price"])]
    if kind.startswith("no-"):
        # Keep layer shapes and initial weights fixed. Zero means training mean.
        mask = [k != kind[3:] for k, fields in groups.items() for _ in fields]
        return x * torch.tensor(mask, dtype=x.dtype)
    return x


def fit(kind, groups, x, y, split, seed, epochs, *, classify=False, validation=False):
    torch.manual_seed(seed)
    train, valid, test = [torch.tensor(np.flatnonzero(mask)) for mask in split]
    x = select_inputs(kind, groups, x)
    net = CornLSTM(x.shape[-1], attention=kind not in ["LSTM", "LSTM-all"])
    optimizer = torch.optim.Adam(net.parameters(), lr=.003, weight_decay=.0001)
    if classify:
        train = train[y[train]!=0]
        valid = valid[y[valid]!=0]
        y = (y>0).float()
    loss = nn.BCEWithLogitsLoss() if classify else nn.SmoothL1Loss(beta=.5)
    best, state, chosen = np.inf, None, 0
    for epoch in range(1, epochs + 1):
        net.train()
        for ids in train[torch.randperm(len(train))].split(64):
            optimizer.zero_grad()
            error = loss(net(x[ids])[0], y[ids])
            error.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optimizer.step()
        net.eval()
        with torch.no_grad():
            val = loss(net(x[valid])[0], y[valid]).item()
        if val < best:
            state, best, chosen = copy.deepcopy(net.state_dict()), val, epoch
        elif epoch - chosen >= 4:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        if validation:
            valid_all = torch.tensor(np.flatnonzero(split[1]))
            def predict(indices):
                value = net(x[indices])[0]
                return (value.sigmoid() if classify else value/100).numpy()
            return predict(valid_all), predict(test), chosen
        pred, w = net(x[test])
        weights = w.squeeze(-1).numpy() if w is not None else None
        # Targets are in percentage points. Return decimal returns to the backtest.
        return pred.numpy()/100, weights, chosen
