import os
import torch
import torch.nn as nn
import numpy as np
import trimesh
import gorilla
import functools
import spconv.pytorch as spconv
from loguru import logger
from typing import Dict, List, Optional
from torch.nn.utils.rnn import pad_sequence

from .point_extractor import PointExtractor
from .Qformer import BertConfig, BertLMHeadModel
from .pointbert.point_encoder import PointTransformer
from .pointmae_encoder import PointMAEEncoder

from peft import get_peft_model, LoraConfig, TaskType

from nala.paths import encoder_path


class PointResampler(nn.Module):
    def __init__(self, num_queries, input_dim, output_dim, num_heads=8, num_layers=2):
        super().__init__()
        self.num_queries = num_queries
        self.output_dim = output_dim

        # 1. Query Tokens
        self.query_tokens = nn.Parameter(torch.zeros(1, num_queries, output_dim))

        self.input_proj = (
            nn.Linear(input_dim, output_dim)
            if input_dim != output_dim
            else nn.Identity()
        )
        self.input_norm = nn.LayerNorm(output_dim)

        # 3. Layers
        self.layers = nn.ModuleList(
            [PerceiverLayer(output_dim, num_heads) for _ in range(num_layers)]
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.query_tokens, std=0.02)
        if isinstance(self.input_proj, nn.Linear):

            nn.init.xavier_uniform_(self.input_proj.weight)
            if self.input_proj.bias is not None:
                nn.init.constant_(self.input_proj.bias, 0)

    def forward(self, encoder_hidden_states, encoder_attention_mask=None):
        """
        encoder_hidden_states: [B, N, D_in]
        encoder_attention_mask: [B, N], 1=valid, 0=pad
        """

        if not torch.isfinite(encoder_hidden_states).all():
            print("Warning: Input to Resampler contains Inf/NaN!")
            encoder_hidden_states = torch.nan_to_num(
                encoder_hidden_states, nan=0.0, posinf=10.0, neginf=-10.0
            )

        batch_size = encoder_hidden_states.shape[0]

        x = self.input_proj(encoder_hidden_states)
        x = self.input_norm(x)

        # 2. Expand Query
        hidden_states = self.query_tokens.expand(batch_size, -1, -1)

        key_padding_mask = None
        if encoder_attention_mask is not None:

            key_padding_mask = encoder_attention_mask == 0

            mask_all_true = key_padding_mask.all(dim=1)  # [B]
            if mask_all_true.any():

                key_padding_mask[mask_all_true, 0] = False

                # 4. Forward Layers
        for layer in self.layers:
            hidden_states = layer(hidden_states, x, key_padding_mask)

        return hidden_states


class PerceiverLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, tgt, memory, memory_key_padding_mask=None):

        # 1. Self Attention
        tgt2 = self.norm1(tgt)
        tgt2, _ = self.self_attn(tgt2, tgt2, tgt2)
        tgt = tgt + self.dropout(tgt2)

        # 2. Cross Attention
        tgt2 = self.norm2(tgt)
        tgt2, _ = self.cross_attn(
            tgt2, memory, memory, key_padding_mask=memory_key_padding_mask
        )
        tgt = tgt + self.dropout(tgt2)

        # 3. FFN
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout(tgt2)

        return tgt


class SceneQueryExtractor(nn.Module):

    POINTBERT_DEFAULT_CFG = {
        "trans_dim": 384,
        "depth": 12,
        "drop_path_rate": 0.1,
        "cls_dim": 40,
        "num_heads": 6,
        "group_size": 32,
        "num_group": 512,
        "point_dims": 6,
        "use_max_pool": False,
        "encoder_dims": 256,
    }
    POINTMAE_DEFAULT_CFG = {
        "trans_dim": 384,
        "depth": 12,
        "drop_path_rate": 0.1,
        "cls_dim": 40,
        "num_heads": 6,
        "group_size": 32,
        "num_group": 64,
        "point_dims": 6,
        "use_max_pool": False,
        "encoder_dims": 384,
    }

    def __init__(
        self,
        num_scene_query_token=256,
        num_asset_query_token=32,
        output_dim=2048,
        point_encoder_cfg=None,
        scene_encoder_ckpt_path=None,
        default_point_encoder_cfg={
            "input_channel": 6,
            "blocks": 5,
            "block_reps": 2,
            "media": 32,
            "normalize_before": True,
            "return_blocks": True,
            "pool": "mean",
        },
        default_point_encoder_asset_cfg=None,
        asset_encoder_type="pointbert",
        asset_encoder_ckpt_path=None,
        device=None,
    ):

        super().__init__()

        self.asset_encoder_type = asset_encoder_type

        if point_encoder_cfg is None:
            point_encoder_cfg = default_point_encoder_cfg

        self.encoder = PointExtractor(**point_encoder_cfg)

        if scene_encoder_ckpt_path is None:
            scene_encoder_ckpt_path = encoder_path(
                "spformer_encoder_uniform_superpoints.pth"
            )

        if os.path.exists(scene_encoder_ckpt_path):
            logger.info(
                f"Loading 3D scene encoder checkpoint from {scene_encoder_ckpt_path}"
            )
            try:
                checkpoint = torch.load(scene_encoder_ckpt_path, map_location="cpu")
                if "model" in checkpoint:
                    state_dict = checkpoint["model"]
                elif "state_dict" in checkpoint:
                    state_dict = checkpoint["state_dict"]
                else:
                    state_dict = checkpoint
                logger.success("Successfully loaded 3D scene encoder weights.")
            except Exception as e:
                logger.error(f"Failed to load 3D scene encoder checkpoint. Error: {e}")
        else:
            logger.warning(f"Scene encoder checkpoint not found. Using random weights.")

        self.device = device
        self.encoder.eval()

        # ---------- Asset encoder: PointBERT or PointMAE ----------
        if asset_encoder_type == "pointmae":
            asset_cfg = default_point_encoder_asset_cfg or self.POINTMAE_DEFAULT_CFG
            ckpt_path = asset_encoder_ckpt_path or encoder_path("pointMAE_pretrain.pth")
            logger.info(
                f"Using Point-MAE asset encoder (num_group={asset_cfg['num_group']}, "
                f"encoder_dims={asset_cfg['encoder_dims']}, trans_dim={asset_cfg['trans_dim']})"
            )
            self.asset_encoder = PointMAEEncoder(**asset_cfg)
            self.asset_encoder.load_checkpoint(ckpt_path)
        else:
            asset_cfg = default_point_encoder_asset_cfg or self.POINTBERT_DEFAULT_CFG
            ckpt_path = asset_encoder_ckpt_path or encoder_path("point_bert_v1.2.pt")
            logger.info(
                f"Using PointBERT asset encoder (num_group={asset_cfg['num_group']}, "
                f"encoder_dims={asset_cfg['encoder_dims']}, trans_dim={asset_cfg['trans_dim']})"
            )
            self.asset_encoder = PointTransformer(**asset_cfg)
            self.asset_encoder.load_checkpoint(ckpt_path)

        self.asset_encoder.eval()

        media_dim = point_encoder_cfg["media"]
        qformer_hidden_size = output_dim

        self.sp_xyz_encoder = nn.Linear(3, media_dim)
        self.scene_size_encoder = nn.Linear(3, media_dim)

        scene_input_dim = media_dim * 3
        self.scene_feature_fusion = nn.Sequential(
            nn.LayerNorm(scene_input_dim),
            nn.Linear(scene_input_dim, scene_input_dim),
            nn.GELU(),
            nn.Linear(scene_input_dim, scene_input_dim),
        )
        self.scene_pc_adapter = nn.Linear(scene_input_dim, 128)

        self.scene_Qformer = PointResampler(
            num_queries=num_scene_query_token, input_dim=128, output_dim=128
        )

        asset_input_dim = asset_cfg.get("trans_dim", 384)
        """"""
        self.asset_pc_adapter = nn.Linear(asset_input_dim, 128)
        self.asset_pos_embedder = nn.Linear(3, 128)

        self.asset_Qformer = PointResampler(
            num_queries=num_asset_query_token, input_dim=256, output_dim=128
        )
        # self.asset_Qformer.eval()

    def get_batches(self, x, batch_offsets):
        """"""

        if torch.is_tensor(batch_offsets):
            offsets = batch_offsets.cpu().tolist()
        else:
            offsets = batch_offsets

        lengths = [offsets[i + 1] - offsets[i] for i in range(len(offsets) - 1)]

        chunks = list(torch.split(x, lengths, dim=0))

        new_feats = pad_sequence(
            chunks, batch_first=True, padding_value=0
        )  # (B, Max_Len, D)

        B, Max_Len, _ = new_feats.shape
        device = x.device

        # range_row: [0, 1, 2, ..., Max_Len-1]
        range_row = torch.arange(Max_Len, device=device).unsqueeze(0)  # (1, Max_Len)
        # lengths_col: [[3], [2], ...]
        lengths_col = torch.tensor(lengths, device=device).unsqueeze(1)  # (B, 1)

        mask = range_row >= lengths_col

        return new_feats, mask

        # @torch.no_grad()

    def forward_batch(self, batched_data: Dict) -> torch.Tensor:
        """"""

        sp_feats, _ = self.encoder(batched_data)

        target_dtype = self.sp_xyz_encoder.weight.dtype

        if sp_feats.dtype != target_dtype:
            sp_feats = sp_feats.to(target_dtype)

        sp_xyz_coords = batched_data["superpoints_centers"]
        size_coords = batched_data["superpoints_scene_sizes"]

        if sp_xyz_coords.dtype != target_dtype:
            sp_xyz_coords = sp_xyz_coords.to(target_dtype)
        if size_coords.dtype != target_dtype:
            size_coords = size_coords.to(target_dtype)

        sp_xyz_encoded = self.sp_xyz_encoder(sp_xyz_coords)
        size_encoded = self.scene_size_encoder(size_coords)

        sp_fused_features = torch.cat([sp_feats, sp_xyz_encoded, size_encoded], dim=-1)
        sp_fused_features = self.scene_feature_fusion(sp_fused_features)

        padded_features, attention_mask = self.get_batches(
            sp_fused_features, batched_data["batch_offsets"]
        )

        empty_indices = attention_mask.sum(dim=1) == 0
        if empty_indices.any():
            attention_mask[empty_indices, 0] = 1.0

        if padded_features.dtype != target_dtype:
            padded_features = padded_features.to(target_dtype)

        pc_embeds = self.scene_pc_adapter(padded_features)

        query_output = self.scene_Qformer.forward(
            encoder_hidden_states=pc_embeds, encoder_attention_mask=attention_mask
        )
        return query_output

        # @torch.no_grad()
        # @torch.no_grad()

    def forward_assets_batch(
        self, batched_data: Dict, counts_per_sample: List[int], chunk_size: int = 16
    ):
        """"""
        assets_input = batched_data["assets_dense"]

        target_dtype = self.asset_pc_adapter.weight.dtype
        if assets_input.dtype != target_dtype:
            assets_input = assets_input.to(target_dtype)

        sp_feats, sp_centers = self.asset_encoder(assets_input, return_centers=True)
        # sp_feats: (Total_N, P, 384)
        # sp_centers: (Total_N, P, 3)

        if torch.isnan(sp_feats).any():
            sp_feats = torch.nan_to_num(sp_feats, nan=0.0)

        if sp_centers.dtype != target_dtype:
            sp_centers = sp_centers.to(target_dtype)

            # 3. Adapter & Pos Embed
        pc_embeds = self.asset_pc_adapter(sp_feats)  # (Total_N, P, 128)
        pos_embed = self.asset_pos_embedder(sp_centers)  # (Total_N, P, 128)

        # ========================================================

        # ========================================================
        pc_embeds = torch.cat([pc_embeds, pos_embed], dim=-1)  # (Total_N, P, 256)

        N_total, P, D = pc_embeds.shape  # D should be 256

        attn_mask = torch.ones(N_total, P, dtype=torch.long, device=pc_embeds.device)

        # Q-Former Forward

        flat_asset_embeds = self.asset_Qformer.forward(
            encoder_hidden_states=pc_embeds, encoder_attention_mask=attn_mask
        )  # -> (Total_N, num_query_tokens, D_out)

        if sum(counts_per_sample) != flat_asset_embeds.shape[0]:

            print(
                f"Warning: Counts sum {sum(counts_per_sample)} != Embeds {flat_asset_embeds.shape[0]}"
            )
            return flat_asset_embeds.unsqueeze(0), torch.ones(
                flat_asset_embeds.shape[0], dtype=torch.bool
            ).to(flat_asset_embeds.device)

        chunks = list(torch.split(flat_asset_embeds, counts_per_sample, dim=0))

        output = pad_sequence(
            chunks, batch_first=True, padding_value=0
        )  # (B, Max_M, Queries, D)

        B = len(chunks)
        Max_M = output.shape[1]

        range_row = torch.arange(Max_M, device=output.device).unsqueeze(0)
        lengths_col = torch.tensor(counts_per_sample, device=output.device).unsqueeze(1)

        mask_assets = range_row < lengths_col  # True = Valid Asset

        return output, mask_assets
