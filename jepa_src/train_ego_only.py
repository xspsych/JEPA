#!/usr/bin/env python3
"""Train a dedicated Ego-Only Trajectory Scorer for has_cam=0 (Stage-1) scenes."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


class EgoOnlyScorer(nn.Module):
    def __init__(self, vocab, dim=256):
        super().__init__()
        self.register_buffer("vocab", torch.as_tensor(vocab, dtype=torch.float32))
        self.ego_gru = nn.GRU(11, dim // 2, num_layers=2, batch_first=True)
        self.ego_mlp = nn.Sequential(nn.Linear(dim // 2 + 44, dim), nn.LayerNorm(dim), nn.SiLU())
        self.traj_mlp = nn.Sequential(nn.Linear(24, dim), nn.LayerNorm(dim), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, 8),
        )

    def forward(self, ego):
        B = ego.shape[0]
        K = self.vocab.shape[0]
        _, h_n = self.ego_gru(ego)
        e = self.ego_mlp(torch.cat([h_n[-1], ego.reshape(B, 44)], dim=-1))
        t = self.traj_mlp(self.vocab.reshape(K, 24))
        x = torch.cat([e.unsqueeze(1).expand(-1, K, -1), t.unsqueeze(0).expand(B, -1, -1)], dim=-1)
        return self.head(x)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = np.load("/mnt/cfs/jepa/configs/vocab_128.npy")
    s = np.load("/mnt/cfs/jepa/data/sensor_cache/navhard_cache.npz")
    tr_p = np.load("/mnt/cfs/jepa/data/train_pdm_targets_128.npz")
    va_p = np.load("/mnt/cfs/jepa/data/val_pdm_targets_128.npz")
    sm = {str(t): i for i, t in enumerate(s["token"])}

    tr_idx = [sm[str(t)] for t in tr_p["token"]]
    va_idx = [sm[str(t)] for t in va_p["token"]]
    tr_ego = torch.from_numpy(s["ego"][tr_idx]).float()
    tr_tgt = torch.from_numpy(tr_p["scores"]).float()
    va_ego = torch.from_numpy(s["ego"][va_idx]).float().to(dev)
    va_tgt = va_p["scores"]
    va_s1 = (s["has_cam"][va_idx] == 0)

    loader = DataLoader(TensorDataset(tr_ego, tr_tgt), batch_size=128, shuffle=True)
    model = EgoOnlyScorer(vocab, dim=256).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-5)

    best_s1 = -1.0
    for ep in range(1, 31):
        model.train()
        for e_b, t_b in loader:
            e_b, t_b = e_b.to(dev), t_b.to(dev)
            opt.zero_grad()
            logits = model(e_b)
            loss = F.binary_cross_entropy_with_logits(logits, t_b)
            log_p = F.log_softmax(logits[:, :, 0] / 0.1, dim=-1)
            tgt_p = F.softmax(t_b[:, :, 0] / 0.1, dim=-1)
            loss = loss + 0.5 * F.kl_div(log_p, tgt_p, reduction="batchmean")
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            p = model(va_ego).sigmoid().cpu().numpy()
        nc, dac, ddc, tlc = p[:,:,1], p[:,:,2], p[:,:,3], p[:,:,4]
        ep_, ttc, hc_ = p[:,:,5], p[:,:,6], p[:,:,7]
        sc = (nc**2) * (dac**2) * ddc * tlc * (5*ep_ + 5*ttc + 2*hc_)/12.0
        k = sc.argmax(1)
        ch = va_tgt[np.arange(len(k)), k]
        s1 = ch[va_s1, 0].mean() * 100
        if s1 > best_s1:
            best_s1 = s1
            torch.save({"model": model.state_dict()}, "/mnt/cfs/jepa/checkpoints/ego_only_best.pt")
        if ep % 5 == 0 or ep == 30:
            print(f"Epoch {ep:02d} | Val ALL={ch[:,0].mean()*100:.2f} | Val S1(nocam)={s1:.2f} (best={best_s1:.2f})", flush=True)


if __name__ == "__main__":
    main()
