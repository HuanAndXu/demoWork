import math

import torch
import torch.nn as nn
from timm.models.layers import DropPath, to_2tuple, trunc_normal_

from icecream import ic
ic.configureOutput(includeContext=True)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
    

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., sr_ratio=1):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        # ic("input")
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x_ = x.permute(0, 2, 1).reshape(B, C, H, W)
            x_ = self.sr(x_).reshape(B, C, -1).permute(0, 2, 1)
            x_ = self.norm(x_)
            kv = self.kv(x_).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        attn_ = (q @ k.transpose(-2, -1))

        '''if self.sr_ratio == 1:
            attn_ = attn_ + attn_.permute(0, 1, 3, 2)'''

        attn = (attn_ * self.scale).softmax(dim=-1)
        attn_copy = attn.clone().detach()
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn_copy

class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, sr_ratio=1):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop, sr_ratio=sr_ratio)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        _x, attn = self.attn(self.norm1(x), H, W)
        x = x + self.drop_path(_x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x, attn


class SIAModule(nn.Module):
    """
    SIA: Synchronous Inhibition and Activation.
    Takes local branch tokens, computes attention-based masks to erase the most salient
    regions (e.g., tumor cores) and forces the network to explore ambiguous boundaries.
    Returns both original features and erased (mined) features.
    """

    def __init__(
        self,
        embed_dim: int,
        attn_heads: int = 8,
        erase_ratio: float = 0.1,
        min_erase_ratio: float = 0.05,
        max_erase_ratio: float = 0.35,
        use_step_schedule: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.attn_heads = attn_heads
        self.erase_ratio = erase_ratio
        self.min_erase_ratio = min_erase_ratio
        self.max_erase_ratio = max_erase_ratio
        self.use_step_schedule = use_step_schedule
        self.norm = nn.LayerNorm(embed_dim)
        self.score_head = nn.Linear(embed_dim, 1)
        self.attn = nn.MultiheadAttention(embed_dim, attn_heads, batch_first=True)

    def _resolve_erase_ratio(self, step=None, total_steps=None):
        if not self.use_step_schedule or step is None or total_steps is None or total_steps <= 0:
            return self.erase_ratio

        progress = max(0.0, min(1.0, float(step) / float(total_steps)))
        dynamic_ratio = self.min_erase_ratio + progress * (self.max_erase_ratio - self.min_erase_ratio)
        return float(dynamic_ratio)

    def forward(self, local_tokens: torch.Tensor, step=None, total_steps=None, return_mask: bool = False):
        """
        Args:
            local_tokens (B, N, C): flattened spatial tokens from the local branch.
            step: current training step for dynamic erasure scheduling.
            total_steps: total training steps for dynamic erasure scheduling.
            return_mask: whether to return the generated erasure mask.
        Returns:
            original_tokens: untouched complete features.
            mined_tokens: mined features after erasing high-confidence salient regions.
        """
        original_tokens = local_tokens
        x = self.norm(local_tokens)
        attn_out, attn_weights = self.attn(x, x, x, need_weights=True)

        # Attention saliency over token keys.
        attn_saliency = attn_weights.mean(dim=1)  # (B, N)
        response_saliency = torch.sigmoid(self.score_head(attn_out).squeeze(-1))  # (B, N)
        saliency = attn_saliency + response_saliency

        erase_ratio = self._resolve_erase_ratio(step=step, total_steps=total_steps)
        num_tokens = saliency.shape[-1]
        k = max(1, min(num_tokens, int(round(erase_ratio * num_tokens))))
        topk = torch.topk(saliency, k=k, dim=-1).indices

        erase_mask = torch.ones(local_tokens.shape[0], num_tokens, 1, device=local_tokens.device, dtype=local_tokens.dtype)
        erase_mask.scatter_(1, topk.unsqueeze(-1), 0.0)
        mined_tokens = local_tokens.clone()
        mined_tokens = mined_tokens * erase_mask

        if return_mask:
            return original_tokens, mined_tokens, erase_mask

        return original_tokens, mined_tokens


class RSMModule(nn.Module):
    """
    RSM: Region Self-Modulation Fusion.
    Cross-attends global Mamba tokens (as Query) to SIA-mined local tokens (as Key/Value),
    producing an enhanced fused feature map.
    """

    def __init__(self, embed_dim: int, attn_heads: int = 8, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.attn_heads = attn_heads
        self.q_norm = nn.LayerNorm(embed_dim)
        self.kv_norm = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim, attn_heads, batch_first=True)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(drop),
        )
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(self, global_tokens: torch.Tensor, local_mined_tokens: torch.Tensor, return_attn: bool = False):
        """
        Args:
            global_tokens (B, Ng, C): tokens from Vision Mamba.
            local_mined_tokens (B, Nl, C): mined tokens from SIA.
        Returns:
            feature_map_plus (B, Ng, C): enhanced fused feature map.
        """
        q = self.q_norm(global_tokens)
        kv = self.kv_norm(local_mined_tokens)
        fused_delta, attn = self.cross_attn(q, kv, kv, need_weights=return_attn)

        # Region self-modulation: residual cross-attention + token MLP refinement.
        feature_map_plus = global_tokens + fused_delta
        feature_map_plus = feature_map_plus + self.mlp(feature_map_plus)
        feature_map_plus = self.out_norm(feature_map_plus)

        if return_attn:
            return feature_map_plus, attn
        return feature_map_plus
