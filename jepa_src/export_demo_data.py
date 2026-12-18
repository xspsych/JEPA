#!/usr/bin/env python3
"""Export real Held-out Test & Warmup scenarios, BEV maps, camera views, and ensemble predictions for the Web Demo."""
import base64, io, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, "/mnt/cfs/jepa/src")
from model_hydra_bev_v2 import HydraBEVPlannerV2
from model_hydra_bev_v4 import HydraBEVPlannerV4
from train_ego_only_v2 import EgoOnlyScorerV2

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab = np.load("/mnt/cfs/jepa/configs/vocab_128.npy")

m2 = HydraBEVPlannerV2(vocab=vocab, dim=256, pretrained=False, img_h=256, img_w=512).to(dev)
m2.load_state_dict(torch.load("/mnt/cfs/jepa/checkpoints/hydra_bev_v2_hd/best.pt", map_location=dev, weights_only=False)["model"])
m2.eval()

m4 = HydraBEVPlannerV4(vocab=vocab, dim=256, pretrained=False, img_h=256, img_w=512).to(dev)
m4.load_state_dict(torch.load("/mnt/cfs/jepa/checkpoints/hydra_bev_v4_hd/best.pt", map_location=dev, weights_only=False)["model"])
m4.eval()

df_test = pd.read_csv("/mnt/cfs/jepa/results/eval_final_ens_test.csv")
df_warm = pd.read_csv("/mnt/cfs/jepa/results/eval_final_ens_warmup.csv")

s_nh = np.load("/mnt/cfs/jepa/data/sensor_cache/navhard_cache_hd.npz")
nh_map = {str(t): i for i, t in enumerate(s_nh["token"])}

# Pick 12 diverse Held-out Test scenarios with camera (has_cam=1):
# 4 high-score (>0.92), 4 medium-hard turning/crowded (0.65-0.90), 4 challenging edge cases (0.3-0.65 or interesting maneuvers)
test_cam = df_test[df_test["token"].map(lambda t: t in nh_map and s_nh["has_cam"][nh_map[t]] == 1)].copy()
high = test_cam[test_cam["pdm_score"] >= 0.90].sort_values("ego_progress", ascending=False).head(4)
mid = test_cam[(test_cam["pdm_score"] >= 0.65) & (test_cam["pdm_score"] < 0.90)].head(4)
hard = test_cam[(test_cam["pdm_score"] > 0.05) & (test_cam["pdm_score"] < 0.65)].head(4)
picked = pd.concat([high, mid, hard], ignore_index=True)

def img_to_b64(arr_chw_uint8):
    # arr is (3, H, W) uint8
    hwc = np.transpose(arr_chw_uint8, (1, 2, 0))
    im = Image.fromarray(hwc)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

scenarios = []
with torch.no_grad():
    for idx_row, row in picked.iterrows():
        tok = str(row["token"])
        si = nh_map[tok]
        ego = torch.from_numpy(s_nh["ego"][si:si+1]).float().to(dev)
        imgs_u8 = s_nh["imgs"][si]  # (5, 3, 256, 512)
        imgs = torch.from_numpy(imgs_u8[None].copy()).to(dev, dtype=torch.float32) / 255.0
        projs = torch.from_numpy(s_nh["projs"][si:si+1]).float().to(dev)
        hc = torch.from_numpy(s_nh["has_cam"][si:si+1]).to(dev)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            l2, b2 = m2(ego, imgs, projs, hc)
            l4, b4 = m4(ego, imgs, projs, hc)
        p = (0.7 * l2.float() + 0.3 * l4.float()).sigmoid()[0].cpu().numpy()  # (128, 8)
        bev_pred = (0.7 * b2.float() + 0.3 * b4.float()).sigmoid()[0].cpu().numpy()  # (3, 64, 64)
        bev_gt = s_nh["bev"][si]  # (3, 64, 64)

        nc, dac, ddc, tlc = p[:,1], p[:,2], p[:,3], p[:,4]
        ep, ttc, hc_ = p[:,5], p[:,6], p[:,7]
        mult = (nc**2.5) * (dac**1.5) * ddc * tlc * (5*ep + 5*ttc + 2*hc_) / 12.0
        sc = 0.7 * mult + 0.3 * p[:,0]
        best_k = int(sc.argmax())

        ego_now = s_nh["ego"][si, -1]  # (11,)
        speed = float(np.hypot(ego_now[3], ego_now[4]))
        cmd_idx = int(np.argmax(ego_now[7:11])) if ego_now[7:11].max() > 0.5 else 3
        cmd_name = ["Left", "Straight", "Right", "Unknown"][cmd_idx]

        # Quantize BEV maps to 0-100 ints to keep JSON compact
        bev_pred_q = np.round(bev_pred * 100).astype(int).tolist()
        bev_gt_q = np.round(bev_gt * 100).astype(int).tolist()

        scenarios.append({
            "id": int(idx_row),
            "token": tok,
            "split": "Held-out Test",
            "category": "Optimal" if row["pdm_score"] >= 0.90 else ("Moderate" if row["pdm_score"] >= 0.65 else "Challenging"),
            "speed_mps": round(speed, 2),
            "command": cmd_name,
            "official_metrics": {
                "epdms": round(float(row["pdm_score"]), 4),
                "nc": round(float(row["no_at_fault_collisions"]), 3),
                "dac": round(float(row["drivable_area_compliance"]), 3),
                "ddc": round(float(row["driving_direction_compliance"]), 3),
                "tlc": round(float(row["traffic_light_compliance"]), 3),
                "ep": round(float(row["ego_progress"]), 3),
                "ttc": round(float(row["time_to_collision_within_bound"]), 3),
                "hc": round(float(row["history_comfort"]), 3),
            },
            "best_k": best_k,
            "pred_scores": np.round(sc, 4).tolist(),
            "pred_sub": np.round(p, 3).tolist(),  # (128, 8)
            "bev_pred": bev_pred_q,
            "bev_gt": bev_gt_q,
            "cams": {
                "CAM_F0": img_to_b64(imgs_u8[0]),
                "CAM_L0": img_to_b64(imgs_u8[1]),
                "CAM_R0": img_to_b64(imgs_u8[2]),
                "CAM_B0": img_to_b64(imgs_u8[3]),
            }
        })

summary = {
    "warmup": {
        "n": int(len(df_warm)),
        "epdms": round(float(df_warm["pdm_score"].mean() * 100), 2),
        "nc": round(float(df_warm["no_at_fault_collisions"].mean()), 3),
        "dac": round(float(df_warm["drivable_area_compliance"].mean()), 3),
        "ddc": round(float(df_warm["driving_direction_compliance"].mean()), 3),
        "tlc": round(float(df_warm["traffic_light_compliance"].mean()), 3),
        "ep": round(float(df_warm["ego_progress"].mean()), 3),
        "ttc": round(float(df_warm["time_to_collision_within_bound"].mean()), 3),
        "hc": round(float(df_warm["history_comfort"].mean()), 3),
    },
    "test": {
        "n": int(len(df_test)),
        "epdms": round(float(df_test["pdm_score"].mean() * 100), 2),
        "nc": round(float(df_test["no_at_fault_collisions"].mean()), 3),
        "dac": round(float(df_test["drivable_area_compliance"].mean()), 3),
        "ddc": round(float(df_test["driving_direction_compliance"].mean()), 3),
        "tlc": round(float(df_test["traffic_light_compliance"].mean()), 3),
        "ep": round(float(df_test["ego_progress"].mean()), 3),
        "ttc": round(float(df_test["time_to_collision_within_bound"].mean()), 3),
        "hc": round(float(df_test["history_comfort"].mean()), 3),
    },
    "val": {"n": 714, "epdms": 66.37, "s1": 57.90, "s2": 67.15},
    "vocab": np.round(vocab, 3).tolist(),  # (128, 8, 3)
    "scenarios": scenarios,
}

out_path = Path("/mnt/cfs/jepa/results/demo_data.json")
out_path.write_text(json.dumps(summary))
print(f"Exported {len(scenarios)} scenarios to {out_path} ({out_path.stat().st_size / 1024 / 1024:.2f} MB)")
