"""RECLAIM v2: lightweight SHARED neural ranking model over repair candidates.

One small MLP scores every candidate (x, a) of an object from candidate-specific diagnostics d(x, a), their
within-object centred copies, a procedure one-hot and the 17 object descriptors. Supervision = complete corrected
geometry: the exact polygon IoU of EVERY generated candidate against the corrected OBB.
  loss = ListNet( softmax(s), softmax(IoU / T) ) + w_iou * MSE( sigmoid(h_iou), IoU ) + w_succ * BCE( h_succ, IoU >= tau )
Hyper-parameters are fixed in experiments/v2/prereg_reclaim_v2.json (no tuning on evaluation data).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class _Net(nn.Module):
    def __init__(self, n_in, hidden=(64, 32), dropout=0.1):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]; d = h
        self.body = nn.Sequential(*layers)
        self.score = nn.Linear(d, 1); self.iou = nn.Linear(d, 1); self.succ = nn.Linear(d, 1)
    def forward(self, x):
        z = self.body(x)
        return self.score(z).squeeze(-1), self.iou(z).squeeze(-1), self.succ(z).squeeze(-1)

class NeuralRanker:
    def __init__(self, hidden=(64, 32), dropout=0.1, w_iou=0.5, w_succ=0.5, temp=0.05, tau=0.70, seed=0,
                 epochs=300, lr=1e-3, wd=1e-4):
        self.hidden, self.dropout, self.w_iou, self.w_succ = hidden, dropout, w_iou, w_succ
        self.temp, self.tau, self.seed, self.epochs, self.lr, self.wd = temp, tau, seed, epochs, lr, wd

    def fit(self, Fs, Ys):
        """Fs: [N, K, d] candidate features, Ys: [N, K] exact IoU of each candidate vs corrected geometry."""
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        Fs = np.asarray(Fs, np.float32); Ys = np.asarray(Ys, np.float32)
        N, K, d = Fs.shape
        flat = Fs.reshape(-1, d)
        self.mu = flat.mean(0); self.sd = flat.std(0) + 1e-6
        X = torch.tensor((Fs - self.mu) / self.sd)
        Y = torch.tensor(Ys)
        self.net = _Net(d, self.hidden, self.dropout)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        target = F.softmax(Y / self.temp, dim=1)
        succ = (Y >= self.tau).float()
        self.net.train()
        for _ in range(self.epochs):
            s, hi, hs = self.net(X.reshape(-1, d))
            s, hi, hs = s.reshape(N, K), hi.reshape(N, K), hs.reshape(N, K)
            loss = -(target * F.log_softmax(s, dim=1)).sum(1).mean()
            if self.w_iou:
                loss = loss + self.w_iou * F.mse_loss(torch.sigmoid(hi), Y)
            if self.w_succ:
                loss = loss + self.w_succ * F.binary_cross_entropy_with_logits(hs, succ)
            opt.zero_grad(); loss.backward(); opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict(self, Fk):
        """Fk: [K, d] -> (scores, predicted IoU, P(IoU >= tau))"""
        X = torch.tensor((np.asarray(Fk, np.float32) - self.mu) / self.sd)
        s, hi, hs = self.net(X)
        return s.numpy(), torch.sigmoid(hi).numpy(), torch.sigmoid(hs).numpy()
