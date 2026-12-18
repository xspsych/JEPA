"""Hydra-BEV-JEPA v4: Spatial Motion BEV + 64x64 Exact Safety-Edge Trajectory Sampling."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_hydra_bev_v2 import MultiViewBackboneV2, GeometryBEVLiftV2


class HydraBEVPlannerV4(nn.Module):
    def __init__(self, vocab, dim=256, pretrained=True, img_h=256, img_w=512, backbone="resnet34"):
        super().__init__()
        self.img_h = img_h
        self.img_w = img_w
        self.register_buffer("vocab", torch.as_tensor(vocab, dtype=torch.float32))  # (K, 8, 3)

        xy = self.vocab[:, :, :2]  # (K, 8, 2)
        yaw = self.vocab[:, :, 2]  # (K, 8)
        nx = -torch.sin(yaw)
        ny = torch.cos(yaw)
        offsets = []
        for lat in (-1.0, 0.0, 1.0):
            px = xy[:, :, 0] + lat * nx
            py = xy[:, :, 1] + lat * ny
            u_g = (-py / 32.0).clamp(-1.0, 1.0)
            v_g = ((16.0 - px) / 32.0).clamp(-1.0, 1.0)
            offsets.append(torch.stack([u_g, v_g], dim=-1))
        self.register_buffer("traj_grid", torch.cat(offsets, dim=1), persistent=False)  # (K, 24, 2)

        self.vision = MultiViewBackboneV2(out_dim=dim, pretrained=pretrained, backbone=backbone)
        self.bev_lift = GeometryBEVLiftV2(feat_dim=dim, bev_h=32, bev_w=32, img_h=float(img_h), img_w=float(img_w))

        # Spatial motion lifter for CAM_F0(t) - CAM_F0(t-1.5s) -> 32x32 BEV residual
        self.motion_lift = GeometryBEVLiftV2(feat_dim=dim // 2, bev_h=32, bev_w=32, img_h=float(img_h), img_w=float(img_w))
        self.motion_in = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim // 2),
            nn.SiLU(inplace=True),
        )
        self.motion_out = nn.Sequential(
            nn.Conv2d(dim // 2, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
        )
        nn.init.zeros_(self.motion_out[1].weight)

        self.ego_gru = nn.GRU(11, dim // 2, num_layers=2, batch_first=True)
        self.ego_proj = nn.Sequential(nn.Linear(dim // 2, dim), nn.LayerNorm(dim), nn.SiLU())
        self.temp_proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.SiLU())

        self.bev_pos = nn.Parameter(torch.randn(1, dim, 32, 32) * 0.02)
        self.bev_down = nn.Sequential(
            nn.Conv2d(dim, dim, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.SiLU(inplace=True),
        )
        self.bev_enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim, nhead=8, dim_feedforward=dim * 4, dropout=0.1, batch_first=True, norm_first=True),
            num_layers=2,
        )

        self.bev_head = nn.Sequential(
            nn.ConvTranspose2d(dim, dim // 2, 4, stride=2, padding=1),
            nn.BatchNorm2d(dim // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim // 2, 3, 3, padding=1),
        )

        # Trajectory-aligned local features:
        # 8 * (dim//4) from 32x32 BEV latent + 8 * 12 from 64x64 BEV safety probs (9 raw + 3 min/max/mean) + 24 raw coords
        self.local_compress = nn.Conv2d(dim, dim // 4, 1, bias=False)
        self.local_traj_mlp = nn.Sequential(
            nn.Linear(8 * (dim // 4 + 12) + 24, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

        self.traj_dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=dim, nhead=8, dim_feedforward=dim * 4, dropout=0.1, batch_first=True, norm_first=True),
            num_layers=3,
        )
        self.score_head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(dim, 8),
        )

    def forward(self, ego, imgs, projs, has_cam=None):
        B = ego.shape[0]
        K = self.vocab.shape[0]
        mean = torch.tensor([0.485, 0.456, 0.406], device=imgs.device).view(1, 1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=imgs.device).view(1, 1, 3, 1, 1)
        x = (imgs - mean) / std
        feats = self.vision(x.reshape(B * 5, 3, self.img_h, self.img_w)).reshape(B, 5, -1, self.img_h // 8, self.img_w // 8)

        cam_now = feats[:, :4]
        f0_diff_map = feats[:, 0] - feats[:, 4]
        f0_diff = f0_diff_map.mean(dim=(-2, -1))
        if has_cam is not None:
            m = has_cam.view(B, 1, 1, 1, 1).float()
            cam_now = cam_now * m
            f0_diff_map = f0_diff_map * has_cam.view(B, 1, 1, 1).float()
            f0_diff = f0_diff * has_cam.view(B, 1).float()

        bev_static = self.bev_lift(cam_now, projs)
        mot_feat = self.motion_in(f0_diff_map).unsqueeze(1)  # (B, 1, dim//2, Hc, Wc)
        bev_motion = self.motion_out(self.motion_lift(mot_feat, projs[:, 0:1]))
        bev_32 = bev_static + bev_motion + self.bev_pos  # (B, dim, 32, 32)
        bev_logits = self.bev_head(bev_32)  # (B, 3, 64, 64)

        _, h_n = self.ego_gru(ego)
        ego_tok = self.ego_proj(h_n[-1]).unsqueeze(1)
        temp_tok = self.temp_proj(f0_diff).unsqueeze(1)
        bev_16 = self.bev_down(bev_32).flatten(2).transpose(1, 2)
        memory = self.bev_enc(torch.cat([ego_tok, temp_tok, bev_16], dim=1))

        grid = self.traj_grid.unsqueeze(0).expand(B, -1, -1, -1)  # (B, K, 24, 2)
        # 1) Sample 32x32 BEV latent
        lat_sampled = F.grid_sample(self.local_compress(bev_32), grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        lat_sampled = lat_sampled.reshape(B, -1, K, 3, 8).mean(dim=3).permute(0, 2, 3, 1).reshape(B, K, -1)

        # 2) Sample 64x64 BEV semantic probs WITHOUT downsampling & WITHOUT blurring lateral edges!
        bev_probs = bev_logits.sigmoid()  # (B, 3, 64, 64): [drivable, centerline, agents]
        prob_sampled = F.grid_sample(bev_probs, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        prob_3lat = prob_sampled.reshape(B, 3, K, 3, 8)  # (B, ch=3, K, lat=3, t=8)
        min_driv = prob_3lat[:, 0].min(dim=2).values      # (B, K, 8)
        mean_ctr = prob_3lat[:, 1].mean(dim=2)            # (B, K, 8)
        max_agnt = prob_3lat[:, 2].max(dim=2).values      # (B, K, 8)
        safety_summary = torch.stack([min_driv, mean_ctr, max_agnt], dim=1).permute(0, 2, 3, 1).reshape(B, K, 24)
        prob_raw = prob_3lat.permute(0, 2, 4, 1, 3).reshape(B, K, 72)

        traj_raw = self.vocab.reshape(1, K, 24).expand(B, -1, -1)
        q = self.local_traj_mlp(torch.cat([lat_sampled, prob_raw, safety_summary, traj_raw], dim=-1))
        q_out = self.traj_dec(q, memory)
        pred_logits = self.score_head(q_out)
        return pred_logits, bev_logits
