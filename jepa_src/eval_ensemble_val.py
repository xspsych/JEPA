#!/usr/bin/env python3
import sys, numpy as np, torch
sys.path.insert(0, "/mnt/cfs/jepa/src")
from model_hydra_bev import HydraBEVPlanner
from model_hydra_bev_v2 import HydraBEVPlannerV2

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab = np.load("/mnt/cfs/jepa/configs/vocab_128.npy")
s = np.load("/mnt/cfs/jepa/data/sensor_cache/navhard_cache.npz")
vp = np.load("/mnt/cfs/jepa/data/val_pdm_targets_128.npz")
sm = {str(t): i for i, t in enumerate(s["token"])}
idx = [sm[str(t)] for t in vp["token"]]
ego = torch.from_numpy(s["ego"][idx]).float().to(dev)
imgs = torch.from_numpy(s["imgs"][idx]).to(dev, dtype=torch.float32) / 255.0
projs = torch.from_numpy(s["projs"][idx]).float().to(dev)
hc = torch.from_numpy(s["has_cam"][idx]).to(dev)
tgt = vp["scores"]
cam_mask = (hc.cpu().numpy() == 1)

def pred(cls, path):
    m = cls(vocab=vocab, dim=256, pretrained=False).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["model"])
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), 64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p, _ = m(ego[i:i+64], imgs[i:i+64], projs[i:i+64], hc[i:i+64])
            out.append(p.float().sigmoid().cpu().numpy())
    return np.concatenate(out, 0)

p1 = pred(HydraBEVPlanner, "/mnt/cfs/jepa/checkpoints/hydra_bev_v1_pretrain/best.pt")
p2 = pred(HydraBEVPlannerV2, "/mnt/cfs/jepa/checkpoints/hydra_bev_v2/best.pt")
for w1 in [1.0, 0.5, 0.4, 0.3, 0.0]:
    p = w1 * p1 + (1 - w1) * p2
    nc, dac, ddc, tlc = p[:,:,1], p[:,:,2], p[:,:,3], p[:,:,4]
    ep, ttc, hc_ = p[:,:,5], p[:,:,6], p[:,:,7]
    sc = (nc**2.5) * (dac**2.5) * ddc * tlc * (5*ep + 5*ttc + 2*hc_)/12.0
    k = sc.argmax(1)
    ch = tgt[np.arange(len(k)), k]
    print(f"w1={w1:.1f} | ALL={ch[:,0].mean()*100:.2f} | S1={ch[~cam_mask,0].mean()*100:.2f} | S2={ch[cam_mask,0].mean()*100:.2f} | NC={ch[:,1].mean():.3f} DAC={ch[:,2].mean():.3f} EP={ch[:,5].mean():.3f}")
