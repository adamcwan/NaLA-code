"""
Point-MAE feature encoder wrapper.

Wraps the Point-MAE pretrained encoder for asset feature extraction,
providing the same interface as PointBERT's PointTransformer:
    input:  (B, N, C)  where C=6 (XYZ+RGB) or C=3 (XYZ)
    output: (B, G+1, trans_dim) features  [+ (B, G+1, 3) centers if return_centers=True]

Architecture mirrors Point-MAE's MaskTransformer encoder (without masking)
so that pretrained weights load directly.  The Point-MAE source code under
Point-MAE/ is NOT modified; this file re-implements the same layer definitions
to avoid import-path issues.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_
from collections import OrderedDict

from .pointbert.dvae import Group
from .pointbert.point_encoder import Mlp as _BertMlp


# ---------------------------------------------------------------------------
# Point-MAE Encoder (patch embedding): Conv1d, 3-channel XYZ input
# Matches module.MAE_encoder.encoder.* in pretrained checkpoint
# ---------------------------------------------------------------------------
class MAEPatchEncoder(nn.Module):
    """Identical to Point-MAE's `Encoder` class in models/Point_MAE.py."""

    def __init__(self, encoder_channel):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1),
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.encoder_channel, 1),
        )

    def forward(self, point_groups):
        """point_groups: (B, G, M, 3) -> feature_global: (B, G, C)"""
        bs, g, n, _ = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, 3)
        feature = self.first_conv(point_groups.transpose(2, 1))       # (BG, 256, n)
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]   # (BG, 256, 1)
        feature = torch.cat([feature_global.expand(-1, -1, n), feature], dim=1)
        feature = self.second_conv(feature)                           # (BG, C, n)
        feature_global = torch.max(feature, dim=2, keepdim=False)[0]  # (BG, C)
        return feature_global.reshape(bs, g, self.encoder_channel)


# ---------------------------------------------------------------------------
# Transformer building blocks (with DropPath, matching Point-MAE)
# ---------------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
                 attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.):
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


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                       act_layer=act_layer, drop=drop)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                              qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim=768, depth=4, num_heads=12, mlp_ratio=4.,
                 qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0.):
        super().__init__()
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                  qkv_bias=qkv_bias, qk_scale=qk_scale,
                  drop=drop_rate, attn_drop=attn_drop_rate,
                  drop_path=drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate)
            for i in range(depth)
        ])

    def forward(self, x, pos):
        for block in self.blocks:
            x = block(x + pos)
        return x


# ---------------------------------------------------------------------------
# PointMAEEncoder: drop-in replacement for PointBERT's PointTransformer
# ---------------------------------------------------------------------------
class PointMAEEncoder(nn.Module):
    """
    Point-MAE encoder for asset feature extraction.

    Matches PointBERT PointTransformer interface:
        forward(pts, return_centers=False)
        - pts:  (B, N, C) where C >= 3 (only XYZ used by encoder)
        - out:  (B, G+1, trans_dim)  or  ((B, G+1, trans_dim), (B, G+1, 3))
    """

    def __init__(
        self,
        trans_dim=384,
        depth=12,
        drop_path_rate=0.1,
        num_heads=6,
        group_size=32,
        num_group=64,
        encoder_dims=384,
        # kept for API compat with PointBERT cfg; ignored by Point-MAE
        cls_dim=40,
        point_dims=6,
        use_max_pool=False,
    ):
        super().__init__()

        self.trans_dim = trans_dim
        self.depth = depth
        self.drop_path_rate = drop_path_rate
        self.num_heads = num_heads
        self.group_size = group_size
        self.num_group = num_group
        self.encoder_dims = encoder_dims
        self.use_max_pool = use_max_pool

        # FPS + KNN grouper (reuses PointBERT's Group which handles C > 3)
        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)

        # Patch encoder: Point-MAE's encoder (3-channel XYZ input)
        self.encoder = MAEPatchEncoder(encoder_channel=self.encoder_dims)

        # Bridge if encoder_dims != trans_dim (Point-MAE default: both 384)
        if self.encoder_dims != self.trans_dim:
            self.reduce_dim = nn.Linear(self.encoder_dims, self.trans_dim)
        else:
            self.reduce_dim = nn.Identity()

        # CLS token (randomly initialized, same as PointTransformer finetune)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.trans_dim))
        self.cls_pos = nn.Parameter(torch.randn(1, 1, self.trans_dim))

        # Positional embedding (matches Point-MAE MaskTransformer.pos_embed)
        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.trans_dim),
        )

        # Transformer encoder (matches Point-MAE MaskTransformer.blocks)
        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)]
        self.blocks = TransformerEncoder(
            embed_dim=self.trans_dim,
            depth=self.depth,
            drop_path_rate=dpr,
            num_heads=self.num_heads,
        )

        self.norm = nn.LayerNorm(self.trans_dim)

        trunc_normal_(self.cls_token, std=.02)
        trunc_normal_(self.cls_pos, std=.02)

    def load_checkpoint(self, mae_ckpt_path):
        """
        Load pretrained Point-MAE weights.

        The checkpoint has keys like:
            module.MAE_encoder.encoder.*
            module.MAE_encoder.blocks.blocks.*
            module.MAE_encoder.norm.*
            module.MAE_encoder.pos_embed.*

        We remap them to match our model's state dict.
        """
        ckpt = torch.load(mae_ckpt_path, map_location='cpu')

        if 'base_model' in ckpt:
            raw = ckpt['base_model']
        elif 'model' in ckpt:
            raw = ckpt['model']
        elif 'state_dict' in ckpt:
            raw = ckpt['state_dict']
        else:
            raw = ckpt

        # Step 1: strip "module." prefix
        base_ckpt = OrderedDict()
        for k, v in raw.items():
            new_k = k.replace("module.", "")
            base_ckpt[new_k] = v

        # Step 2: remap MAE_encoder.* → our model keys
        remapped = OrderedDict()
        for k, v in base_ckpt.items():
            if k.startswith('MAE_encoder.'):
                new_k = k[len('MAE_encoder.'):]
                remapped[new_k] = v

        # Step 3: filter to only keys that exist in our model
        my_keys = set(self.state_dict().keys())
        filtered = OrderedDict()
        for k, v in remapped.items():
            if k in my_keys:
                filtered[k] = v

        incompatible = self.load_state_dict(filtered, strict=False)

        loaded = len(filtered)
        missing = len(incompatible.missing_keys)
        unexpected = len(incompatible.unexpected_keys)
        print(f"[PointMAE] Loaded {loaded} params from {mae_ckpt_path}")
        if incompatible.missing_keys:
            print(f"[PointMAE] Missing keys ({missing}): {incompatible.missing_keys}")
        if incompatible.unexpected_keys:
            print(f"[PointMAE] Unexpected keys ({unexpected}): {incompatible.unexpected_keys}")

    def forward(self, pts, return_centers=False):
        """
        Args:
            pts: (B, N, C) point cloud, C >= 3. Only XYZ used for encoding.
            return_centers: if True, also return group center coordinates.

        Returns:
            x: (B, G+1, trans_dim) token features (CLS + group tokens)
            full_centers: (B, G+1, 3) if return_centers is True
        """
        target_dtype = self.pos_embed[0].weight.dtype
        if pts.dtype != target_dtype:
            pts = pts.to(target_dtype)

        # Group: FPS + KNN.  PointBERT's Group handles C > 3 internally.
        neighborhood, center = self.group_divider(pts)
        # neighborhood: (B, G, M, C)  center: (B, G, 3)

        # MAEPatchEncoder only takes XYZ (3 channels); strip RGB if present
        if neighborhood.shape[-1] > 3:
            neighborhood_xyz = neighborhood[:, :, :, :3]
        else:
            neighborhood_xyz = neighborhood
        group_input_tokens = self.encoder(neighborhood_xyz)  # (B, G, encoder_dims)
        group_input_tokens = self.reduce_dim(group_input_tokens)  # (B, G, trans_dim)

        # CLS token
        B = group_input_tokens.size(0)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        cls_pos = self.cls_pos.expand(B, -1, -1)

        # Positional embedding from group centers
        pos = self.pos_embed(center)  # (B, G, trans_dim)

        # Prepend CLS
        x = torch.cat((cls_tokens, group_input_tokens), dim=1)   # (B, G+1, trans_dim)
        pos = torch.cat((cls_pos, pos), dim=1)                   # (B, G+1, trans_dim)

        # Transformer
        x = self.blocks(x, pos)
        x = self.norm(x)  # (B, G+1, trans_dim)

        if not self.use_max_pool:
            if return_centers:
                cls_center = center.mean(dim=1, keepdim=True)
                full_centers = torch.cat([cls_center, center], dim=1)  # (B, G+1, 3)
                return x, full_centers
            return x

        # Max-pool mode (rarely used)
        concat_f = torch.cat([x[:, 0], x[:, 1:].max(1)[0]], dim=-1).unsqueeze(1)
        return concat_f
