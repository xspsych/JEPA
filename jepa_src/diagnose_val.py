#!/usr/bin/env python3
"""Diagnose Stage-1 vs Stage-2 EPDMS and selection formula on NavHard Val."""
import sys
import numpy as np
import torch
sys.path.insert(0, "/mnt/cfs/jepa/src")
from model_hydra_bev import HydraBEVPlanner
from model_hydra_bev_v2 import HydraBEVPlannerV2

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab = np.load("/mnt/cfs/jepa/configs/vocab_128.npy")
sensor_npz = np.load("/mnt/cfs/jepa/data/sensor_cache/navhard_cache.npz")
val_pdm = np.load("/mnt/cfs/jepa/data/val_pdm_targets_128.npz")

s_map = {str(t): i for i, t in enumerate(sensor_npz["token"])}
idx = [s_map[str(t)] for t in val_pdm["token"]]
ego = torch.from_numpy(sensor_npz["ego"][idx]).float().to(device)
imgs = torch.from_numpy(sensor_npz["imgs"][idx]).to(device, dtype=torch.float32) / 255.0
projs = torch.from_numpy(sensor_npz["projs"][idx]).float().to(device)
has_cam = torch.from_numpy(sensor_npz["has_cam"][idx]).to(device)
tgt = val_pdm["scores"]  # (714, 128, 8)
cam_mask = (has_cam.cpu().numpy() == 1)

for name, arch, path in [
    ("v1_pretrain", "v1", "/mnt/cfs/jepa/checkpoints/hydra_bev_v1_pretrain/best.pt"),
    ("v2_scratch", "v2", "/mnt/cfs/jepa/checkpoints/hydra_bev_v2/best.pt"),
]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cls = HydraBEVPlannerV2 if arch == "v2" else HydraBEVPlanner
    m = cls(vocab=vocab, dim=256, pretrained=False).to(device)
    m.load_state_dict(ckpt["model"])
    m.eval()
    probs_list = []
    with torch.no_grad():
        for s in range(0, len(idx), 64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p, _ = m(ego[s:s+64], imgs[s:s+64], projs[s:s+64], has_cam[s:s+64])
            probs_list.append(p.float().sigmoid().cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)
    nc, dac, ddc, tlc = probs[:, :, 1], probs[:, :, 2], probs[:, :, 3], probs[:, :, 4]
    ep, ttc, hc = probs[:, :, 5], probs[:, :, 6], probs[:, :, 7]
    epdms_hat = nc * dac * ddc * tlc * (5.0 * ep + 5.0 * ttc + 2.0 * hc) / 12.0

    for label, score_mat in [
        ("comb(0.5/0.5)", 0.5 * probs[:, :, 0] + 0.5 * epdms_hat),
        ("pure_score", probs[:, :, 0]),
        ("pure_epdms_hat", epdms_hat),
        ("risk_pow2", (nc**2) * (dac**2) * ddc * tlc * (5.0 * ep + 5.0 * ttc + 2.0 * hc) / 12.0),
        ("risk_pow3", (nc**3) * (dac**3) * ddc * tlc * (5.0 * ep + 5.0 * ttc + 2.0 * hc) / 12.0),
    ]:
        k = score_mat.argmax(axis=1)
        chosen = tgt[np.arange(len(k)), k]
        s1 = chosen[~cam_mask, 0].mean() * 100
        s2 = chosen[cam_mask, 0].mean() * 100
        all_s = chosen[:, 0].mean() * 100
        print(f"[{name}] {label:16s} | ALL={all_s:.2f} | S1(nocam)={s1:.2f} | S2(cam)={s2:.2f} | NC={chosen[:,1].mean():.3f} DAC={chosen[:,2].mean():.3f} EP={chosen[:,5].mean():.3f}")
    print(f"[{name}] ORACLE: ALL={tgt[:,:,0].max(1).mean()*100:.2f} | S1={tgt[~cam_mask,:,0].max(1).mean()*100:.2f} | S2={tgt[cam_mask,:,0].max(1).mean()*100:.2f}")
