import functools

# import torch_scatter
import spconv.pytorch as spconv
import torch
import torch.nn as nn
import torch.nn.functional as F

# from torch_scatter import scatter_max, scatter_mean
from .backbone import ResidualBlock, UBlock


def scatter_mean(src, index, dim=0, dim_size=None):
    """"""
    if dim != 0:
        raise NotImplementedError("This simple version assumes dim=0")

    if dim_size is None:
        dim_size = int(index.max()) + 1

    out = torch.zeros((dim_size,) + src.shape[1:], device=src.device, dtype=src.dtype)
    out.scatter_add_(0, index.unsqueeze(-1).expand_as(src), src)

    count = torch.bincount(index, minlength=dim_size).clamp(min=1)
    count = count.view(-1, *([1] * (src.dim() - 1)))

    return out / count


class PointExtractor(nn.Module):
    def __init__(
        self,
        input_channel: int = 6,
        blocks: int = 5,
        block_reps: int = 2,
        media: int = 32,
        normalize_before=True,
        return_blocks=True,
        pool="mean",
        fix_module=[],
        pretrained=None,
    ):
        super().__init__()

        # backbone and pooling
        self.input_conv = spconv.SparseSequential(
            spconv.SubMConv3d(
                input_channel,
                media,
                kernel_size=3,
                padding=1,
                bias=False,
                indice_key="subm1",
            )
        )
        block = ResidualBlock
        norm_fn = functools.partial(nn.BatchNorm1d, eps=1e-4, momentum=0.1)
        block_list = [media * (i + 1) for i in range(blocks)]
        self.unet = UBlock(
            block_list,
            norm_fn,
            block_reps,
            block,
            indice_key_id=1,
            normalize_before=normalize_before,
            return_blocks=return_blocks,
        )
        self.output_layer = spconv.SparseSequential(
            norm_fn(media), nn.ReLU(inplace=True)
        )
        self.pool = pool

        self.init_weights()

        for module in fix_module:
            if "." in module:
                module, params = module.split(".")
                module = getattr(self, module)
                params = getattr(module, params)
                for param in params.parameters():
                    param.requires_grad = False
            else:
                module = getattr(self, module)
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, batch):
        return self.feat(**batch)

    def feat(
        self,
        voxel_coords,
        p2v_map,
        v2p_map,
        spatial_shape,
        feats,
        superpoints,
        batch_offsets,
        **kwargs
    ):
        batch_size = len(batch_offsets) - 1

        num_voxels = voxel_coords.shape[0]
        voxel_feats = scatter_mean(feats, p2v_map.long(), dim=0, dim_size=num_voxels)

        # ========================================================
        # [Fix] SpConv BF16 Crash

        # ========================================================

        run_dtype = torch.float32

        if voxel_feats.dtype != run_dtype:
            voxel_feats = voxel_feats.to(run_dtype)

        x = spconv.SparseConvTensor(
            voxel_feats, voxel_coords.int(), spatial_shape, batch_size
        )

        def run_module_in_dtype(module, input_tensor, dtype):

            original_weights = {}
            for name, param in module.named_parameters():
                original_weights[name] = param.data

                param.data = param.data.to(dtype)

            try:

                output = module(input_tensor)
            finally:

                for name, param in module.named_parameters():
                    param.data = original_weights[name]

            return output

            # 1. Input Conv

        x = run_module_in_dtype(self.input_conv, x, run_dtype)

        affected_modules = [self.input_conv, self.unet, self.output_layer]
        original_params = []

        for mod in affected_modules:
            for param in mod.parameters():
                original_params.append((param, param.data))
                param.data = param.data.to(run_dtype)

        try:

            x = spconv.SparseConvTensor(
                voxel_feats, voxel_coords.int(), spatial_shape, batch_size
            )
            x = self.input_conv(x)
            x, _ = self.unet(x)
            x = self.output_layer(x)

        finally:

            for param, original_data in original_params:
                param.data = original_data

        x_feats = x.features[p2v_map.long()]

        if x_feats.dtype != torch.bfloat16:
            x_feats = x_feats.to(torch.bfloat16)

        dense_features = x_feats

        if self.pool == "mean":
            x_out = scatter_mean(x_feats, superpoints, dim=0)
        elif self.pool == "max":
            x_out = scatter_mean(x_feats, superpoints, dim=0)

        return x_out, dense_features
