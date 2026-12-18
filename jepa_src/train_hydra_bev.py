#!/usr/bin/env python3
"""Train HydraBEVPlanner on strictly isolated navhard Train split, validate on Val split."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model_hydra_bev import HydraBEVPlanner
from model_hydra_bev_v2 import HydraBEVPlannerV2
from model_hydra_bev_v3 import HydraBEVPlannerV3
from model_hydra_bev_v4 import HydraBEVPlannerV4


class CachedNavDataset(Dataset):
    def __init__(self, sensor_npz, pdm_npz):
        s_map = {t: i for i, t in enumerate(sensor_npz["token"])}
        p_tokens = pdm_npz["token"]
        idx = [s_map[t] for t in p_tokens]
        self.ego = torch.from_numpy(sensor_npz["ego"][idx]).float()
        self.imgs = sensor_npz["imgs"][idx]  # keep uint8 in RAM, convert per batch
        self.projs = torch.from_numpy(sensor_npz["projs"][idx]).float()
        self.bev = torch.from_numpy(sensor_npz["bev"][idx]).float()
        self.has_cam = torch.from_numpy(sensor_npz["has_cam"][idx])
        self.targets = torch.from_numpy(pdm_npz["scores"]).float()  # (N, K, 8)

    def __len__(self):
        return len(self.ego)

    def __getitem__(self, i):
        return (
            self.ego[i],
            torch.from_numpy(self.imgs[i].copy()),
            self.projs[i],
            self.bev[i],
            self.has_cam[i],
            self.targets[i],
        )


def dice_loss(logits, targets):
    p = logits.sigmoid()
    num = 2.0 * (p * targets).sum(dim=(2, 3)) + 1.0
    den = p.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + 1.0
    return (1.0 - num / den).mean()


def compute_loss(pred_logits, bev_logits, targets, bev_targets):
    # Weight hard safety terms (pdm_score, nc, dac, ddc) higher
    w = torch.tensor([2.0, 2.0, 2.0, 1.5, 1.0, 1.0, 1.0, 0.5], device=pred_logits.device).view(1, 1, 8)
    bce_scores = (F.binary_cross_entropy_with_logits(pred_logits, targets, reduction="none") * w).mean()
    # Softmax ListNet / KL distillation on pdm_score (temperature=0.08)
    log_p = F.log_softmax(pred_logits[:, :, 0] / 0.08, dim=-1)
    tgt_p = F.softmax(targets[:, :, 0] / 0.08, dim=-1)
    kl_rank = F.kl_div(log_p, tgt_p, reduction="batchmean")
    bev_loss = F.binary_cross_entropy_with_logits(bev_logits, bev_targets) + dice_loss(bev_logits, bev_targets)
    return bce_scores + 0.6 * kl_rank + 0.5 * bev_loss, bce_scores.item(), kl_rank.item(), bev_loss.item()


@torch.no_grad()
def evaluate_val(model, loader, device):
    model.eval()
    chosen_scores = []
    oracle_scores = []
    sub_scores = []
    for ego, imgs, projs, bev, has_cam, targets in loader:
        ego, projs, has_cam = ego.to(device), projs.to(device), has_cam.to(device)
        imgs = imgs.to(device, dtype=torch.float32) / 255.0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred_logits, _ = model(ego, imgs, projs, has_cam)
        probs = pred_logits.float().sigmoid()
        # Official EPDMS proxy from predicted sub-metrics
        nc, dac, ddc, tlc = probs[:, :, 1], probs[:, :, 2], probs[:, :, 3], probs[:, :, 4]
        ep, ttc, hc = probs[:, :, 5], probs[:, :, 6], probs[:, :, 7]
        epdms_hat = nc * dac * ddc * tlc * (5.0 * ep + 5.0 * ttc + 2.0 * hc) / 12.0
        # Use risk-aware power-2 weighting (validated in diagnose_val.py)
        comb = (nc**2) * (dac**2) * ddc * tlc * (5.0 * ep + 5.0 * ttc + 2.0 * hc) / 12.0
        best_idx = comb.argmax(dim=-1).cpu()
        tgt_np = targets.numpy()
        for b in range(len(best_idx)):
            k = int(best_idx[b])
            chosen_scores.append(float(tgt_np[b, k, 0]))
            oracle_scores.append(float(tgt_np[b, :, 0].max()))
            sub_scores.append(tgt_np[b, k])
    sub_mean = np.mean(sub_scores, axis=0)
    return float(np.mean(chosen_scores)), float(np.mean(oracle_scores)), sub_mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arch", choices=["v1", "v2", "v3", "v4"], default="v1")
    ap.add_argument("--backbone", choices=["resnet34", "resnet50", "convnext_tiny"], default="resnet34")
    ap.add_argument("--hd", action="store_true")
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--out-dir", type=str, default="/mnt/cfs/jepa/checkpoints/hydra_bev_v1")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = np.load("/mnt/cfs/jepa/configs/vocab_128.npy")
    if args.smoke:
        cls = {"v1": HydraBEVPlanner, "v2": HydraBEVPlannerV2, "v3": HydraBEVPlannerV3}[args.arch]
        model = cls(vocab=vocab, dim=args.dim, pretrained=True).to(device)
        ego = torch.randn(4, 4, 11, device=device)
        imgs = torch.rand(4, 5, 3, 128, 256, device=device)
        projs = torch.randn(4, 4, 3, 4, device=device)
        has_cam = torch.ones(4, dtype=torch.uint8, device=device)
        targets = torch.rand(4, 128, 8, device=device)
        bev_t = torch.randint(0, 2, (4, 3, 64, 64), device=device).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p, b = model(ego, imgs, projs, has_cam)
            loss, _, _, _ = compute_loss(p.float(), b.float(), targets, bev_t)
        loss.backward()
        peak_mb = torch.cuda.max_memory_allocated() / 1024**2
        print(f"SMOKE_OK loss={loss.item():.4f} peak_vram={peak_mb:.1f} MiB", flush=True)
        return

    cache_file = "/mnt/cfs/jepa/data/sensor_cache/navhard_cache_hd.npz" if args.hd else "/mnt/cfs/jepa/data/sensor_cache/navhard_cache.npz"
    sensor_npz = np.load(cache_file)
    train_pdm = np.load("/mnt/cfs/jepa/data/train_pdm_targets_128.npz")
    val_pdm = np.load("/mnt/cfs/jepa/data/val_pdm_targets_128.npz")

    train_ds = CachedNavDataset(sensor_npz, train_pdm)
    val_ds = CachedNavDataset(sensor_npz, val_pdm)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    if args.arch == "v2":
        model = HydraBEVPlannerV2(vocab=vocab, dim=args.dim, pretrained=True, img_h=(256 if args.hd else 128), img_w=(512 if args.hd else 256), backbone=args.backbone).to(device)
    elif args.arch == "v4":
        model = HydraBEVPlannerV4(vocab=vocab, dim=args.dim, pretrained=True, img_h=(256 if args.hd else 128), img_w=(512 if args.hd else 256), backbone=args.backbone).to(device)
    else:
        cls = {"v1": HydraBEVPlanner, "v3": HydraBEVPlannerV3}[args.arch]
        model = cls(vocab=vocab, dim=args.dim, pretrained=True).to(device)
    if args.init_ckpt:
        ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        msd = model.state_dict()
        filtered = {k: v for k, v in ckpt["model"].items() if k in msd and msd[k].shape == v.shape}
        model.load_state_dict(filtered, strict=False)
        print(f"Initialized {len(filtered)}/{len(msd)} tensors from {args.init_ckpt}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)

    best_val = -1.0
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        n_steps = 0
        for ego, imgs, projs, bev, has_cam, targets in train_loader:
            ego = ego.to(device, non_blocking=True)
            imgs = imgs.to(device, dtype=torch.float32, non_blocking=True) / 255.0
            if args.aug:
                # Photometric jitter + slight ego noise
                b_sz = imgs.shape[0]
                gain = torch.empty((b_sz, 1, 3, 1, 1), device=device).uniform_(0.8, 1.2)
                bias = torch.empty((b_sz, 1, 3, 1, 1), device=device).uniform_(-0.08, 0.08)
                imgs = (imgs * gain + bias).clamp(0.0, 1.0)
                ego = ego + 0.02 * torch.randn_like(ego) * torch.tensor([1,1,0.1, 1,1, 1,1, 0,0,0,0], device=device)
            projs = projs.to(device, non_blocking=True)
            bev = bev.to(device, non_blocking=True)
            has_cam = has_cam.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_logits, bev_logits = model(ego, imgs, projs, has_cam)
                loss, l_bce, l_kl, l_bev = compute_loss(pred_logits.float(), bev_logits.float(), targets, bev)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += loss.item()
            n_steps += 1
        sched.step()

        val_score, val_oracle, sub_mean = evaluate_val(model, val_loader, device)
        peak_mb = torch.cuda.max_memory_allocated() / 1024**2
        rec = {
            "epoch": epoch,
            "train_loss": ep_loss / max(1, n_steps),
            "val_epdms": val_score,
            "val_oracle": val_oracle,
            "nc": float(sub_mean[1]),
            "dac": float(sub_mean[2]),
            "ep": float(sub_mean[5]),
            "ttc": float(sub_mean[6]),
            "hc": float(sub_mean[7]),
            "peak_mb": peak_mb,
            "elapsed_s": time.time() - t0,
        }
        history.append(rec)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={rec['train_loss']:.4f} | "
            f"val_EPDMS={val_score*100:.2f} (oracle={val_oracle*100:.2f}) | "
            f"NC={sub_mean[1]:.3f} DAC={sub_mean[2]:.3f} EP={sub_mean[5]:.3f} | "
            f"VRAM={peak_mb:.0f}MB",
            flush=True,
        )
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, out_dir / "last.pt")
        if val_score > best_val:
            best_val = val_score
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch, "val_epdms": val_score}, out_dir / "best.pt")

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"DONE best_val_EPDMS={best_val*100:.2f}", flush=True)


if __name__ == "__main__":
    main()
