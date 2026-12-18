#!/usr/bin/env python3
"""Train an improved Stage-1 (has_cam=0) Ego-Only Scorer with kinematics + S1 weighting."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


class EgoOnlyScorerV2(nn.Module):
    def __init__(self, vocab, dim=256):
        super().__init__()
        self.register_buffer("vocab", torch.as_tensor(vocab, dtype=torch.float32))  # (K, 8, 3)
        # Precompute trajectory kinematic descriptors: (K, 24 + 8)
        xy = self.vocab[:, :, :2]
        dxy = torch.diff(F.pad(xy, (0, 0, 1, 0)), dim=1)  # (K, 8, 2)
        spd = torch.norm(dxy, dim=-1) / 0.5  # (K, 8)
        traj_feat = torch.cat([self.vocab.reshape(-1, 24), spd], dim=-1)  # (K, 32)
        self.register_buffer("traj_feat", traj_feat, persistent=False)

        self.ego_gru = nn.GRU(11, dim // 2, num_layers=2, batch_first=True)
        self.ego_mlp = nn.Sequential(nn.Linear(dim // 2 + 44, dim), nn.LayerNorm(dim), nn.SiLU())
        self.traj_mlp = nn.Sequential(nn.Linear(32, dim), nn.LayerNorm(dim), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(dim, 8),
        )

    def forward(self, ego):
        B = ego.shape[0]
        K = self.vocab.shape[0]
        _, h_n = self.ego_gru(ego)
        e = self.ego_mlp(torch.cat([h_n[-1], ego.reshape(B, 44)], dim=-1))
        t = self.traj_mlp(self.traj_feat)
        x = torch.cat([e.unsqueeze(1).expand(-1, K, -1), t.unsqueeze(0).expand(B, -1, -1)], dim=-1)
        return self.head(x)


def train_with_weight(s1_weight, lr=1e-3, epochs=40, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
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
    tr_s1 = torch.from_numpy((s["has_cam"][tr_idx] == 0).astype(np.float32))
    va_ego = torch.from_numpy(s["ego"][va_idx]).float().to(dev)
    va_tgt = va_p["scores"]
    va_s1 = (s["has_cam"][va_idx] == 0)

    if s1_weight < 0:
        # S1 only
        mask = tr_s1 > 0.5
        tr_ego, tr_tgt, tr_w = tr_ego[mask], tr_tgt[mask], torch.ones(mask.sum())
    else:
        tr_w = torch.where(tr_s1 > 0.5, torch.tensor(float(s1_weight)), torch.tensor(1.0))

    loader = DataLoader(TensorDataset(tr_ego, tr_tgt, tr_w), batch_size=64, shuffle=True)
    model = EgoOnlyScorerV2(vocab, dim=256).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_s1 = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for e_b, t_b, w_b in loader:
            e_b, t_b, w_b = e_b.to(dev), t_b.to(dev), w_b.to(dev)
            opt.zero_grad()
            logits = model(e_b)
            bce = F.binary_cross_entropy_with_logits(logits, t_b, reduction="none").mean(dim=(1, 2))
            log_p = F.log_softmax(logits[:, :, 0] / 0.1, dim=-1)
            tgt_p = F.softmax(t_b[:, :, 0] / 0.1, dim=-1)
            kl = F.kl_div(log_p, tgt_p, reduction="none").sum(dim=-1)
            loss = ((bce + 0.6 * kl) * w_b).mean()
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
            best_state = {k_: v_.clone() for k_, v_ in model.state_dict().items()}
    print(f"s1_weight={s1_weight} | best Val S1(nocam)={best_s1:.2f}", flush=True)
    return best_s1, best_state


if __name__ == "__main__":
    best_overall = -1.0
    best_st = None
    for w in [-1, 10.0, 5.0]:
        s1, st = train_with_weight(w)
        if s1 > best_overall:
            best_overall = s1
            best_st = st
    torch.save({"model": best_st, "val_s1": best_overall}, "/mnt/cfs/jepa/checkpoints/ego_only_v2_best.pt")
    print(f"Saved ego_only_v2_best.pt with Val S1={best_overall:.2f}", flush=True)
