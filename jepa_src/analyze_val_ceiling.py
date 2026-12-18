#!/usr/bin/env python3
import sys, numpy as np, torch
sys.path.insert(0, "/mnt/cfs/jepa/src")
from model_hydra_bev_v2 import HydraBEVPlannerV2
from train_ego_only import EgoOnlyScorer

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab = np.load("/mnt/cfs/jepa/configs/vocab_128.npy")
s_hd = np.load("/mnt/cfs/jepa/data/sensor_cache/navhard_cache_hd.npz")
vp = np.load("/mnt/cfs/jepa/data/val_pdm_targets_128.npz")
sm_hd = {str(t): i for i, t in enumerate(s_hd["token"])}
idx_hd = [sm_hd[str(t)] for t in vp["token"]]

ego = torch.from_numpy(s_hd["ego"][idx_hd]).float().to(dev)
imgs_hd = s_hd["imgs"][idx_hd]
projs = torch.from_numpy(s_hd["projs"][idx_hd]).float().to(dev)
hc = torch.from_numpy(s_hd["has_cam"][idx_hd]).to(dev)
tgt = vp["scores"]  # (714, 128, 8): [epdms, nc, dac, ddc, tlc, ep, ttc, hc]
cam_mask = (hc.cpu().numpy() == 1)

m2 = HydraBEVPlannerV2(vocab=vocab, dim=256, pretrained=False, img_h=256, img_w=512).to(dev)
m2.load_state_dict(torch.load("/mnt/cfs/jepa/checkpoints/hydra_bev_v2_hd/best.pt", map_location=dev, weights_only=False)["model"])
m2.eval()
out = []
with torch.no_grad():
    for i in range(0, len(idx_hd), 16):
        ib = torch.from_numpy(imgs_hd[i:i+16].copy()).to(dev, dtype=torch.float32) / 255.0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p, _ = m2(ego[i:i+16], ib, projs[i:i+16], hc[i:i+16])
        out.append(p.float().sigmoid().cpu().numpy())
p2 = np.concatenate(out, 0)

m_ego = EgoOnlyScorer(vocab, dim=256).to(dev)
m_ego.load_state_dict(torch.load("/mnt/cfs/jepa/checkpoints/ego_only_best.pt", map_location=dev, weights_only=False)["model"])
m_ego.eval()
with torch.no_grad():
    p_ego = m_ego(ego).sigmoid().cpu().numpy()
p2[~cam_mask] = p_ego[~cam_mask]

names = ["EPDMS", "NC", "DAC", "DDC", "TLC", "EP", "TTC", "HC"]
best_k = tgt[:, :, 0].argmax(1)
oracle = tgt[np.arange(len(tgt)), best_k]
print("=== ORACLE ===")
print(f"ALL={oracle[:,0].mean()*100:.2f} | S1={oracle[~cam_mask,0].mean()*100:.2f} | S2={oracle[cam_mask,0].mean()*100:.2f}")
print("  " + " ".join(f"{n}={oracle[:,i].mean():.3f}" for i, n in enumerate(names)))

for w_epdms in [0.0, 0.2, 0.5, 1.0]:
    for pw_nc in [1.0, 1.5, 2.0, 2.5]:
        for pw_dac in [1.0, 1.5, 2.0, 2.5]:
            nc, dac, ddc, tlc = p2[:,:,1], p2[:,:,2], p2[:,:,3], p2[:,:,4]
            ep, ttc, hc_ = p2[:,:,5], p2[:,:,6], p2[:,:,7]
            mult = (nc**pw_nc) * (dac**pw_dac) * ddc * tlc * (5*ep + 5*ttc + 2*hc_)/12.0
            sc = (1 - w_epdms) * mult + w_epdms * p2[:,:,0]
            k = sc.argmax(1)
            ch = tgt[np.arange(len(k)), k]
            if ch[:,0].mean()*100 >= 65.4:
                print(f"w_ep={w_epdms:.1f} nc={pw_nc:.1f} dac={pw_dac:.1f} | ALL={ch[:,0].mean()*100:.2f} | S1={ch[~cam_mask,0].mean()*100:.2f} | S2={ch[cam_mask,0].mean()*100:.2f} | NC={ch[:,1].mean():.3f} DAC={ch[:,2].mean():.3f} EP={ch[:,5].mean():.3f} TTC={ch[:,6].mean():.3f} HC={ch[:,7].mean():.3f}")

# Also test direct EPDMS head and multiplicative with pow=2
sc_base = (p2[:,:,1]**2) * (p2[:,:,2]**2) * p2[:,:,3] * p2[:,:,4] * (5*p2[:,:,5] + 5*p2[:,:,6] + 2*p2[:,:,7])/12.0
k_base = sc_base.argmax(1)
ch_base = tgt[np.arange(len(k_base)), k_base]
print("=== BASE v2_hd+EgoS1 (pow=2) ===")
print("  " + " ".join(f"{n}={ch_base[:,i].mean():.3f}" for i, n in enumerate(names)))
print("  S2 only: " + " ".join(f"{n}={ch_base[cam_mask,i].mean():.3f}" for i, n in enumerate(names)))
print("  S2 Oracle: " + " ".join(f"{n}={oracle[cam_mask,i].mean():.3f}" for i, n in enumerate(names)))

# Check gap distribution on S2
gap = oracle[cam_mask, 0] - ch_base[cam_mask, 0]
print(f"S2 gap: mean={gap.mean()*100:.2f}, zero_gap={(gap<1e-6).mean()*100:.1f}%, gap>0.2={(gap>0.2).mean()*100:.1f}%, gap>0.5={(gap>0.5).mean()*100:.1f}%")
# Where does S2 fail? (score < 0.5)
fail = ch_base[cam_mask, 0] < 0.5
print(f"S2 fail (score<0.5): {fail.sum()}/{cam_mask.sum()} ({fail.mean()*100:.1f}%)")
print("  S2 fail mean metrics: " + " ".join(f"{n}={ch_base[cam_mask][fail,i].mean():.3f}" for i, n in enumerate(names)))
print("  S2 fail oracle metrics: " + " ".join(f"{n}={oracle[cam_mask][fail,i].mean():.3f}" for i, n in enumerate(names)))
