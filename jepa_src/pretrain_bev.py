#!/usr/bin/env python3
"""Pretrain HydraBEVPlanner backbone on Train BEV map/agent segmentation (zero Test/Val leakage)."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model_hydra_bev import HydraBEVPlanner
from model_hydra_bev_v2 import HydraBEVPlannerV2


class BEVPretrainDataset(Dataset):
    def __init__(self, sensor_npz, allowed_tokens):
        t_set = set(map(str, allowed_tokens))
        idx = [i for i, t in enumerate(sensor_npz["token"]) if str(t) in t_set and sensor_npz["has_cam"][i] == 1]
        self.ego = torch.from_numpy(sensor_npz["ego"][idx]).float()
        self.imgs = sensor_npz["imgs"][idx]
        self.projs = torch.from_numpy(sensor_npz["projs"][idx]).float()
        self.bev = torch.from_numpy(sensor_npz["bev"][idx]).float()
        self.has_cam = torch.from_numpy(sensor_npz["has_cam"][idx])

    def __len__(self):
        return len(self.ego)

    def __getitem__(self, i):
        return self.ego[i], torch.from_numpy(self.imgs[i].copy()), self.projs[i], self.bev[i], self.has_cam[i]


def dice_loss(logits, targets):
    p = logits.sigmoid()
    num = 2.0 * (p * targets).sum(dim=(2, 3)) + 1.0
    den = p.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + 1.0
    return (1.0 - num / den).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["v1", "v2"], default="v1")
    ap.add_argument("--backbone", choices=["resnet34", "resnet50", "convnext_tiny"], default="resnet34")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--hd", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out-dir", type=str, default="/mnt/cfs/jepa/checkpoints/bev_pretrain_v1")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = json.loads(Path("/mnt/cfs/jepa/configs/splits_navhard.json").read_text())
    train_logs, val_logs = set(splits["train_logs"]), set(splits["val_logs"])
    train_toks, val_toks = [], []
    for p in Path("/mnt/cfs/jepa/data/metric_cache_navhard").glob("*/*/*/metric_cache.pkl"):
        ln = p.parents[2].name
        if ln in train_logs:
            train_toks.append(p.parent.name)
        elif ln in val_logs:
            val_toks.append(p.parent.name)
    cache_file = "/mnt/cfs/jepa/data/sensor_cache/navhard_cache_hd.npz" if args.hd else "/mnt/cfs/jepa/data/sensor_cache/navhard_cache.npz"
    sensor_npz = np.load(cache_file)
    vocab = np.load("/mnt/cfs/jepa/configs/vocab_128.npy")

    train_ds = BEVPretrainDataset(sensor_npz, train_toks)
    val_ds = BEVPretrainDataset(sensor_npz, val_toks)
    print(f"BEV Pretrain ({args.arch}, hd={args.hd}): train={len(train_ds)}, val={len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    if args.arch == "v2":
        model = HydraBEVPlannerV2(vocab=vocab, dim=args.dim, pretrained=True, img_h=(256 if args.hd else 128), img_w=(512 if args.hd else 256), backbone=args.backbone).to(device)
    else:
        model = HydraBEVPlanner(vocab=vocab, dim=args.dim, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=5e-2)
    epochs = args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = 1e9
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for ego, imgs, projs, bev, has_cam in train_loader:
            ego, projs, bev, has_cam = ego.to(device), projs.to(device), bev.to(device), has_cam.to(device)
            imgs = imgs.to(device, dtype=torch.float32) / 255.0
            # Photometric jitter + random side-camera dropout
            bs = imgs.shape[0]
            gain = torch.empty((bs, 1, 3, 1, 1), device=device).uniform_(0.75, 1.25)
            bias = torch.empty((bs, 1, 3, 1, 1), device=device).uniform_(-0.1, 0.1)
            imgs = (imgs * gain + bias).clamp(0.0, 1.0)
            if torch.rand(1).item() < 0.3:
                drop_v = int(torch.randint(1, 4, (1,)).item())
                imgs[:, drop_v] = 0.0
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, bev_logits = model(ego, imgs, projs, has_cam)
                loss = F.binary_cross_entropy_with_logits(bev_logits.float(), bev) + dice_loss(bev_logits.float(), bev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_loss += loss.item()
        sched.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for ego, imgs, projs, bev, has_cam in val_loader:
                ego, projs, bev, has_cam = ego.to(device), projs.to(device), bev.to(device), has_cam.to(device)
                imgs = imgs.to(device, dtype=torch.float32) / 255.0
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, bev_logits = model(ego, imgs, projs, has_cam)
                    loss = F.binary_cross_entropy_with_logits(bev_logits.float(), bev) + dice_loss(bev_logits.float(), bev)
                val_loss += loss.item()
        tr_loss /= max(1, len(train_loader))
        val_loss /= max(1, len(val_loader))
        print(f"Epoch {ep:02d}/{epochs} | train_bev={tr_loss:.4f} | val_bev={val_loss:.4f} | t={time.time()-t0:.1f}s", flush=True)
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(), "epoch": ep, "val_bev": val_loss}, out_dir / "best.pt")

    print(f"BEV PRETRAIN DONE best_val_bev={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
