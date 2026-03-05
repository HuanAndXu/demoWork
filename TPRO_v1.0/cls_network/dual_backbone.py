import os
import sys
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


class LocalResNetBranch(nn.Module):
    """
    Local branch:
    ResNet50 -> deep feature map (layer4) -> spatial flatten tokens.
    """

    def __init__(self, weight_path: str = "/data1/siliangxu/pth/resnet50-19c8e357.pth"):
        super().__init__()
        self.weight_path = weight_path

        backbone = tv_models.resnet50(pretrained=False)
        state_dict = torch.load(self.weight_path, map_location="cpu")
        backbone.load_state_dict(state_dict, strict=True)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def _spatial_flatten(self, feat: torch.Tensor):
        # (B, C, H, W) -> (B, H*W, C)
        return feat.flatten(2).transpose(1, 2).contiguous()

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class GlobalVimBranch(nn.Module):
    """
    Global branch:
    Vim-small -> global token sequence with long-range context.
    """

    def __init__(self, weight_path: str = "/data1/siliangxu/pth/vim_s_midclstok_ft_81p6acc.pth"):
        super().__init__()
        self.weight_path = weight_path
        self.vim = self._build_vim_small()
        # Use Vim as a feature extractor instead of ImageNet classifier.
        if hasattr(self.vim, "head"):
            self.vim.head = nn.Identity()
        self._load_vim_weights()

    def _build_vim_small(self):
        vim_kwargs = dict(
            img_size=224,
            patch_size=16,
            embed_dim=384,
            depth=24,
            rms_norm=True,
            residual_in_fp32=True,
            fused_add_norm=True,
            final_pool_type="none",
            if_abs_pos_embed=True,
            if_rope=True,
            if_rope_residual=True,
            bimamba_type="v2",
            if_cls_token=True,
            if_devide_out=True,
            use_middle_cls_token=True,
        )

        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        try:
            from models_mamba import VisionMamba

            return VisionMamba(**vim_kwargs)
        except (ImportError, ModuleNotFoundError):
            try:
                from models_mamba import Vim

                return Vim(**vim_kwargs)
            except (ImportError, ModuleNotFoundError) as exc:
                raise ModuleNotFoundError(
                    "Cannot import `models_mamba.VisionMamba` or `models_mamba.Vim`. "
                    "Please ensure models_mamba.py exists in project root or is in PYTHONPATH."
                ) from exc

    def _load_vim_weights(self):
        if not self.weight_path or not os.path.exists(self.weight_path):
            raise FileNotFoundError(f"Vim weight path does not exist: {self.weight_path}")

        checkpoint = torch.load(self.weight_path, map_location="cpu")
        if isinstance(checkpoint, dict):
            if "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]
            elif "model" in checkpoint:
                checkpoint = checkpoint["model"]

        # Remove common wrapper prefix if present.
        if isinstance(checkpoint, dict):
            cleaned = {}
            for k, v in checkpoint.items():
                if k.startswith("module."):
                    cleaned[k[len("module."):]] = v
                else:
                    cleaned[k] = v
            checkpoint = cleaned

        # Positional embedding interpolation for transfer across resolutions.
        if isinstance(checkpoint, dict) and "pos_embed" in checkpoint and hasattr(self.vim, "pos_embed"):
            pos_embed_checkpoint = checkpoint["pos_embed"]
            pos_embed_model = self.vim.pos_embed

            if pos_embed_checkpoint.ndim == 3 and pos_embed_model.ndim == 3:
                embedding_size = pos_embed_checkpoint.shape[-1]
                total_model_tokens = pos_embed_model.shape[1]

                # Infer extra tokens (cls/dist...) from model; fallback to 1.
                model_patch_tokens = getattr(getattr(self.vim, "patch_embed", None), "num_patches", None)
                if model_patch_tokens is None:
                    num_extra_tokens = 1
                    curr_next_seq_len = total_model_tokens - num_extra_tokens
                else:
                    curr_next_seq_len = int(model_patch_tokens)
                    num_extra_tokens = max(0, total_model_tokens - curr_next_seq_len)

                checkpoint_next_seq_len = pos_embed_checkpoint.shape[1] - num_extra_tokens

                if checkpoint_next_seq_len != curr_next_seq_len and checkpoint_next_seq_len > 0 and curr_next_seq_len > 0:
                    print(f"Interpolating pos_embed from {checkpoint_next_seq_len} to {curr_next_seq_len}")

                    cls_token_checkpoint = pos_embed_checkpoint[:, :num_extra_tokens]
                    patch_tokens_checkpoint = pos_embed_checkpoint[:, num_extra_tokens:]

                    orig_size = int(math.sqrt(checkpoint_next_seq_len))
                    new_size = int(math.sqrt(curr_next_seq_len))
                    if orig_size * orig_size != checkpoint_next_seq_len or new_size * new_size != curr_next_seq_len:
                        raise ValueError(
                            f"Cannot reshape pos_embed patch tokens to square: "
                            f"src={checkpoint_next_seq_len}, dst={curr_next_seq_len}"
                        )

                    patch_tokens_checkpoint = patch_tokens_checkpoint.reshape(
                        1, orig_size, orig_size, embedding_size
                    ).permute(0, 3, 1, 2)

                    patch_tokens_checkpoint = F.interpolate(
                        patch_tokens_checkpoint,
                        size=(new_size, new_size),
                        mode="bicubic",
                        align_corners=False,
                    )
                    patch_tokens_checkpoint = patch_tokens_checkpoint.permute(0, 2, 3, 1).flatten(1, 2)
                    checkpoint["pos_embed"] = torch.cat((cls_token_checkpoint, patch_tokens_checkpoint), dim=1)

        msg = self.vim.load_state_dict(checkpoint, strict=False)
        print(f"Loaded Vim weights from {self.weight_path}: {msg}")

    def _to_token_sequence(self, output):
        if isinstance(output, dict):
            for key in ["tokens", "x", "last_hidden_state", "global_tokens"]:
                if key in output:
                    output = output[key]
                    break
        elif isinstance(output, (tuple, list)):
            output = output[0]

        if not isinstance(output, torch.Tensor):
            raise TypeError("Vim-small output must be tensor-like token features.")

        if output.dim() == 4:
            # (B, C, H, W) -> (B, H*W, C)
            output = output.flatten(2).transpose(1, 2).contiguous()
        elif output.dim() == 2:
            # (B, C) -> (B, 1, C)
            output = output.unsqueeze(1)
        elif output.dim() != 3:
            raise ValueError("Unsupported Vim-small output shape for token conversion.")

        return output

    def forward(self, x: torch.Tensor):
        # Expected path: (B, 197, 384) with cls token included.
        try:
            x_seq = self.vim.forward_features(x, return_all_tokens=True)
        except TypeError:
            x_seq = self.vim.forward_features(x)

        # Fallback for implementations that still return pooled vectors.
        if x_seq.dim() == 2:
            old_if_cls = getattr(self.vim, "if_cls_token", False)
            old_pool = getattr(self.vim, "final_pool_type", "none")
            self.vim.if_cls_token = False
            self.vim.final_pool_type = "all"
            x_seq = self.vim.forward_features(x)
            self.vim.if_cls_token = old_if_cls
            self.vim.final_pool_type = old_pool

        if x_seq.dim() != 3:
            raise ValueError(f"Unexpected Vim feature shape: {tuple(x_seq.shape)}")

        # Remove cls token when present; keep patch tokens only.
        if x_seq.shape[1] > 196:
            if getattr(self.vim, "use_middle_cls_token", False):
                cls_idx = x_seq.shape[1] // 2
                patch_tokens = torch.cat([x_seq[:, :cls_idx, :], x_seq[:, cls_idx + 1 :, :]], dim=1)
            else:
                patch_tokens = x_seq[:, 1:, :]
        else:
            patch_tokens = x_seq

        b, n, c = patch_tokens.shape
        h = w = int(math.sqrt(n))
        if h * w != n:
            raise ValueError(f"Patch token number is not square: {n}")

        spatial_feat = patch_tokens.permute(0, 2, 1).reshape(b, c, h, w).contiguous()
        return spatial_feat


class DualTrackEncoder(nn.Module):
    """
    Dual-track visual encoder:
    - local branch (ResNet50 tokens)
    - global branch (Vim-small tokens)
    """

    def __init__(
        self,
        local_weight_path: str = "/data1/siliangxu/pth/resnet50-19c8e357.pth",
        global_weight_path: str = "/data1/siliangxu/pth/vim_s_midclstok_ft_81p6acc.pth",
    ):
        super().__init__()
        self.local_branch = LocalResNetBranch(weight_path=local_weight_path)
        self.global_branch = GlobalVimBranch(weight_path=global_weight_path)

    def forward(self, x: torch.Tensor):
        local_tokens = self.local_branch(x)
        global_tokens = self.global_branch(x)
        return local_tokens, global_tokens
