"""Hydra-BEV-JEPA v2: High-Res 32x32 BEV + Trajectory-Aligned Spatial Feature Sampling."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


class MultiViewBackboneV2(nn.Module):
    """ResNet-34/50 or ConvNeXt-Tiny with FPN fusion at /8 resolution for sharper BEV projection."""
    def __init__(self, out_dim=256, pretrained=True, backbone="resnet34"):
        super().__init__()
        self.backbone_name = backbone
        if backbone == "convnext_tiny":
            weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            cn = tv_models.convnext_tiny(weights=weights)
            self.s1 = nn.Sequential(cn.features[0], cn.features[1])  # /4
            self.s2 = nn.Sequential(cn.features[2], cn.features[3])  # /8, 192
            self.s3 = nn.Sequential(cn.features[4], cn.features[5])  # /16, 384
            self.s4 = nn.Sequential(cn.features[6], cn.features[7])  # /32, 768
            in_ch = 192 + 384 + 768
        else:
            if backbone == "resnet50":
                weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
                resnet = tv_models.resnet50(weights=weights)
                in_ch = 512 + 1024 + 2048
            else:
                weights = tv_models.ResNet34_Weights.DEFAULT if pretrained else None
                resnet = tv_models.resnet34(weights=weights)
                in_ch = 128 + 256 + 512
            self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
            self.layer1 = resnet.layer1
            self.layer2 = resnet.layer2
            self.layer3 = resnet.layer3
            self.layer4 = resnet.layer4
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, out_dim, 1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        if self.backbone_name == "convnext_tiny":
            x = self.s1(x)
            f2 = self.s2(x)
            f3 = self.s3(f2)
            f4 = self.s4(f3)
        else:
            x = self.stem(x)
            x = self.layer1(x)
            f2 = self.layer2(x)
            f3 = self.layer3(f2)
            f4 = self.layer4(f3)
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f4_up = F.interpolate(f4, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return self.proj(torch.cat([f2, f3_up, f4_up], dim=1))  # (B*V, out_dim, H/8, W/8)


class GeometryBEVLiftV2(nn.Module):
    """Project 32x32 BEV grid (2.0 m/px) over 3 height planes z={-0.2, 0.5, 1.5} into 4 cameras."""
    def __init__(self, feat_dim=256, bev_h=32, bev_w=32, img_h=128.0, img_w=256.0, orig_h=1080.0, orig_w=1920.0):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.img_h = img_h
        self.img_w = img_w
        self.sx = img_w / orig_w
        self.sy = img_h / orig_h
        xs = torch.linspace(47.0, -15.0, bev_h)
        ys = torch.linspace(31.0, -31.0, bev_w)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        pts = [torch.stack([gx, gy, torch.full_like(gx, z), torch.ones_like(gx)], dim=-1) for z in (-0.2, 0.5, 1.5)]
        self.register_buffer("grid_pts", torch.stack(pts, dim=0).reshape(-1, 4), persistent=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(feat_dim * 3, feat_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(feat_dim, feat_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(feat_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, cam_feats, projs):
        B, V, C, Hc, Wc = cam_feats.shape
        pts = self.grid_pts.t().unsqueeze(0).unsqueeze(0).expand(B, V, -1, -1)
        uvw = torch.matmul(projs, pts)
        z = uvw[:, :, 2:3, :]
        valid = z > 0.5
        u = (uvw[:, :, 0:1, :] / z.clamp(min=0.5)) * self.sx
        v = (uvw[:, :, 1:2, :] / z.clamp(min=0.5)) * self.sy
        u_norm = 2.0 * (u / (self.img_w - 1.0)) - 1.0
        v_norm = 2.0 * (v / (self.img_h - 1.0)) - 1.0
        in_bounds = valid & (u_norm >= -1.0) & (u_norm <= 1.0) & (v_norm >= -1.0) & (v_norm <= 1.0)
        grid = torch.stack([u_norm, v_norm], dim=-1).squeeze(2).reshape(B * V, 3, self.bev_h * self.bev_w, 2)
        sampled = F.grid_sample(
            cam_feats.reshape(B * V, C, Hc, Wc), grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        mask = in_bounds.reshape(B * V, 1, 3, self.bev_h * self.bev_w).float()
        sampled = (sampled * mask).reshape(B, V, C, 3, self.bev_h, self.bev_w)
        weight = mask.reshape(B, V, 1, 3, self.bev_h, self.bev_w).sum(dim=1).clamp(min=1.0)
        bev_3z = sampled.sum(dim=1) / weight
        return self.fuse(bev_3z.reshape(B, C * 3, self.bev_h, self.bev_w))


class HydraBEVPlannerV2(nn.Module):
    def __init__(self, vocab, dim=256, pretrained=True, img_h=128, img_w=256, backbone="resnet34"):
        super().__init__()
        self.img_h = img_h
        self.img_w = img_w
        self.register_buffer("vocab", torch.as_tensor(vocab, dtype=torch.float32))  # (K, 8, 3)
        # Precompute trajectory sample grid in normalized BEV coords [-1, 1] for F.grid_sample
        # BEV grid: x in [-16, 48] (row 0 = +48, row H-1 = -16), y in [-32, 32] (col 0 = +32, col W-1 = -32)
        # Sample 8 waypoints x 3 lateral offsets (-1.0m, 0.0m, +1.0m) = 24 points per trajectory
        xy = self.vocab[:, :, :2]  # (K, 8, 2)
        yaw = self.vocab[:, :, 2]  # (K, 8)
        nx = -torch.sin(yaw)
        ny = torch.cos(yaw)
        offsets = []
        for lat in (-1.0, 0.0, 1.0):
            px = xy[:, :, 0] + lat * nx
            py = xy[:, :, 1] + lat * ny
            # grid_sample expects (col_norm, row_norm) in [-1, 1]
            # col = 32 - py -> col_norm = (32 - py)/32 - 1 = -py / 32.0
            # row = 48 - px -> row_norm = (48 - px)/32 - 1 = (16.0 - px) / 32.0
            u_g = (-py / 32.0).clamp(-1.0, 1.0)
            v_g = ((16.0 - px) / 32.0).clamp(-1.0, 1.0)
            offsets.append(torch.stack([u_g, v_g], dim=-1))
        # (K, 24, 2)
        self.register_buffer("traj_grid", torch.cat(offsets, dim=1), persistent=False)

        self.vision = MultiViewBackboneV2(out_dim=dim, pretrained=pretrained, backbone=backbone)
        self.bev_lift = GeometryBEVLiftV2(feat_dim=dim, bev_h=32, bev_w=32, img_h=float(img_h), img_w=float(img_w))

        self.ego_gru = nn.GRU(11, dim // 2, num_layers=2, batch_first=True)
        self.ego_proj = nn.Sequential(nn.Linear(dim // 2, dim), nn.LayerNorm(dim), nn.SiLU())
        self.temp_proj = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.SiLU())

        # Downsample 32x32 BEV -> 16x16 tokens for global Transformer, keep 32x32 for fine sampling!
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

        # High-res BEV semantic head: 32x32 -> 64x64 (drivable, centerline, agents)
        self.bev_head = nn.Sequential(
            nn.ConvTranspose2d(dim, dim // 2, 4, stride=2, padding=1),
            nn.BatchNorm2d(dim // 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim // 2, 3, 3, padding=1),
        )

        # Trajectory-aligned local feature projector: (dim + 3) * 24 -> dim
        # We pool across the 3 lateral offsets at each of 8 timesteps -> 8 * (dim//4 + 3)
        self.local_compress = nn.Conv2d(dim, dim // 4, 1, bias=False)
        self.local_traj_mlp = nn.Sequential(
            nn.Linear(8 * (dim // 4 + 3) + 24, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

        self.traj_dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=dim, nhead=8, dim_feedforward=dim * 4, dropout=0.1, batch_first=True, norm_first=True),
            num_layers=2,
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
        f0_diff = (feats[:, 0] - feats[:, 4]).mean(dim=(-2, -1))
        if has_cam is not None:
            m = has_cam.view(B, 1, 1, 1, 1).float()
            cam_now = cam_now * m
            f0_diff = f0_diff * has_cam.view(B, 1).float()

        bev_32 = self.bev_lift(cam_now, projs) + self.bev_pos  # (B, dim, 32, 32)
        bev_logits = self.bev_head(bev_32)  # (B, 3, 64, 64)

        _, h_n = self.ego_gru(ego)
        ego_tok = self.ego_proj(h_n[-1]).unsqueeze(1)
        temp_tok = self.temp_proj(f0_diff).unsqueeze(1)
        bev_16 = self.bev_down(bev_32).flatten(2).transpose(1, 2)  # (B, 256, dim)
        memory = self.bev_enc(torch.cat([ego_tok, temp_tok, bev_16], dim=1))

        # Sample BEV latent (dim//4) + predicted BEV semantic probs (3) along each trajectory!
        bev_small = torch.cat([self.local_compress(bev_32), F.avg_pool2d(bev_logits.sigmoid(), 2)], dim=1)  # (B, dim//4 + 3, 32, 32)
        grid = self.traj_grid.unsqueeze(0).expand(B, -1, -1, -1)  # (B, K, 24, 2)
        sampled = F.grid_sample(bev_small, grid, mode="bilinear", padding_mode="zeros", align_corners=True)  # (B, C', K, 24)
        # Average/max across 3 lateral offsets -> (B, C', K, 3, 8) -> mean over 3 -> (B, K, 8 * C')
        sampled = sampled.reshape(B, -1, K, 3, 8).mean(dim=3).permute(0, 2, 3, 1).reshape(B, K, -1)

        traj_raw = self.vocab.reshape(1, K, 24).expand(B, -1, -1)
        q = self.local_traj_mlp(torch.cat([sampled, traj_raw], dim=-1))  # (B, K, dim)
        q_out = self.traj_dec(q, memory)
        pred_logits = self.score_head(q_out)
        return pred_logits, bev_logits
