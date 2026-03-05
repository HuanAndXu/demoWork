import os
import pickle as pkl

import torch
import torch.nn as nn
import torch.nn.functional as F

from cls_network.attention import Block, RSMModule, SIAModule
from cls_network.dual_backbone import DualTrackEncoder


class AdaptiveLayer(nn.Module):
    def __init__(self, in_dim: int, n_ratio: float, out_dim: int):
        super().__init__()
        hidden_dim = max(1, int(in_dim * n_ratio))
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor):
        return self.fc2(self.act(self.fc1(x)))


class GeMPool2d(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x: torch.Tensor):
        p = torch.clamp(self.p, min=1.0)
        x = x.clamp(min=self.eps).pow(p)
        x = F.adaptive_avg_pool2d(x, output_size=1)
        return x.pow(1.0 / p)


class TPROModel(nn.Module):
    def __init__(
        self,
        cls_num_classes: int = 4,
        embed_dim: int = 512,
        local_token_dim: int = 2048,
        global_token_dim: int = 384,
        n_ratio: float = 0.5,
        kam_depth: int = 2,
        kam_heads: int = 8,
        local_weight_path: str = "/data1/siliangxu/pth/resnet50-19c8e357.pth",
        global_weight_path: str = "/data1/siliangxu/pth/vim_s_midclstok_ft_81p6acc.pth",
        label_feature_path: str = None,
        knowledge_feature_path: str = None,
        **kwargs,
    ):
        super().__init__()
        self.cls_num_classes = cls_num_classes
        self.embed_dim = embed_dim

        self.encoder = DualTrackEncoder(
            local_weight_path=local_weight_path,
            global_weight_path=global_weight_path,
        )

        self.local_proj = nn.Linear(local_token_dim, embed_dim)
        self.global_proj = nn.Linear(global_token_dim, embed_dim)

        self.sia = SIAModule(embed_dim=embed_dim, attn_heads=kam_heads, erase_ratio=0.1)
        self.rsm = RSMModule(embed_dim=embed_dim, attn_heads=kam_heads)

        self.knowledge_attention = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=kam_heads,
                    mlp_ratio=4.0,
                    qkv_bias=True,
                    qk_scale=None,
                    drop=0.0,
                    attn_drop=0.0,
                    drop_path=0.0,
                    norm_layer=nn.LayerNorm,
                    sr_ratio=1,
                )
                for _ in range(kam_depth)
            ]
        )

        label_features = self._load_text_features(label_feature_path)
        knowledge_features = self._load_text_features(knowledge_feature_path)
        self.register_buffer("label_features", label_features, persistent=False)
        self.register_buffer("knowledge_features", knowledge_features, persistent=False)

        self.label_adapter = AdaptiveLayer(self.label_features.shape[-1], n_ratio, embed_dim)
        self.knowledge_adapter = AdaptiveLayer(self.knowledge_features.shape[-1], n_ratio, embed_dim)

        # Global auxiliary branch (Mamba -> GeM -> FC), used for L_aux.
        self.global_gmp = GeMPool2d(p=3.0)
        self.global_classifier = nn.Linear(global_token_dim, cls_num_classes)

        # Learnable temperature for final cross-modal similarity.
        self.logit_scale = nn.Parameter(torch.ones([1]) * (1.0 / 0.07))

    def _load_text_features(self, feature_path: str):
        if feature_path is None:
            return torch.zeros(self.cls_num_classes, self.embed_dim)

        path = feature_path if feature_path.endswith(".pkl") else feature_path + ".pkl"
        if not os.path.isabs(path):
            path = os.path.join("./text&features/text_features", path)

        with open(path, "rb") as f:
            fea = pkl.load(f)

        if isinstance(fea, torch.Tensor):
            return fea.float().cpu()
        return torch.tensor(fea, dtype=torch.float32)

    def _ensure_spatial_shape(self, feat):
        if feat.dim() == 4:
            return feat
        if feat.dim() != 3:
            raise ValueError(f"Unexpected feature shape: {tuple(feat.shape)}")
        b, n, c = feat.shape
        hw = int(n ** 0.5)
        if hw * hw != n:
            raise ValueError(f"Token number is not square: {n}")
        return feat.transpose(1, 2).reshape(b, c, hw, hw).contiguous()

    def get_param_groups(self):
        regularized = []
        not_regularized = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.endswith(".bias") or len(param.shape) == 1:
                not_regularized.append(param)
            else:
                regularized.append(param)
        return [{"params": regularized}, {"params": not_regularized, "weight_decay": 0.0}]

    def forward(self, x: torch.Tensor, step=None, total_steps=None):
        # 1) Dual-track spatial features
        local_spatial_feat, global_spatial_feat = self.encoder(x)
        local_spatial_feat = self._ensure_spatial_shape(local_spatial_feat)
        global_spatial_feat = self._ensure_spatial_shape(global_spatial_feat)

        # 2) Mamba global auxiliary classifier (for L_aux)
        global_vec = self.global_gmp(global_spatial_feat).flatten(1)   # [B, 384]
        cls_global = self.global_classifier(global_vec)                # [B, C]

        # 3) SIA (local) + RSM (local/global fusion) in token space
        local_tokens_raw = local_spatial_feat.flatten(2).transpose(1, 2).contiguous()    # [B, Nl, 2048]
        global_tokens_raw = global_spatial_feat.flatten(2).transpose(1, 2).contiguous()  # [B, Ng, 384]
        local_tokens = self.local_proj(local_tokens_raw)                                    # [B, Nl, 512]
        global_tokens = self.global_proj(global_tokens_raw)                                 # [B, Ng, 512]

        sia_before, sia_after = self.sia(local_tokens, step=step, total_steps=total_steps)
        feat_fuse_tokens = self.rsm(global_tokens, sia_after)                                  # [B, Ng, 512]

        # 4) Knowledge correction: concat visual fuse tokens and knowledge tokens
        knowledge_tokens = self.knowledge_adapter(self.knowledge_features.to(x.device))
        knowledge_tokens = knowledge_tokens.unsqueeze(0).expand(x.size(0), -1, -1)
        kam_tokens = torch.cat([feat_fuse_tokens, knowledge_tokens], dim=1)

        for blk in self.knowledge_attention:
            kam_tokens, _ = blk(kam_tokens, H=1, W=kam_tokens.shape[1])

        feat_enhanced = kam_tokens[:, : feat_fuse_tokens.shape[1], :]  # [B, Ng, 512]

        # 5) Final decision: ONLY cross-modal similarity produces CAM
        label_tokens = self.label_adapter(self.label_features.to(x.device))  # [C, 512]
        feat_enhanced = F.normalize(feat_enhanced, p=2, dim=-1)
        label_tokens = F.normalize(label_tokens, p=2, dim=-1)
        scale = torch.clamp(self.logit_scale, min=1e-6)
        sim = scale * torch.einsum("bnc,kc->bnk", feat_enhanced, label_tokens)  # [B, Ng, C]

        b, _, hg, wg = global_spatial_feat.shape
        cam_final = sim.permute(0, 2, 1).reshape(b, self.cls_num_classes, hg, wg).contiguous()
        cls_final = F.adaptive_avg_pool2d(cam_final, 1).squeeze(-1).squeeze(-1)

        # Output order:
        # cls_final, cam_final, cls_global, (sia_before, sia_after)
        return cls_final, cam_final, cls_global, (sia_before, sia_after)


class ClsNetwork(TPROModel):
    def __init__(
        self,
        backbone=None,
        cls_num_classes: int = 4,
        stride=None,
        pretrained: bool = True,
        n_ratio: float = 0.5,
        k_fea_path: str = None,
        l_fea_path: str = None,
        local_weight_path: str = "/data1/siliangxu/pth/resnet50-19c8e357.pth",
        global_weight_path: str = "/data1/siliangxu/pth/vim_s_midclstok_ft_81p6acc.pth",
        **kwargs,
    ):
        super().__init__(
            cls_num_classes=cls_num_classes,
            n_ratio=n_ratio,
            local_weight_path=local_weight_path,
            global_weight_path=global_weight_path,
            label_feature_path=l_fea_path,
            knowledge_feature_path=k_fea_path,
            **kwargs,
        )
