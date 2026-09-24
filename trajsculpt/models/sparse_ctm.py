import time
from collections import OrderedDict

import torch
import torch.nn as nn
import MinkowskiEngine as ME
import numpy as np
from pykeops.torch import LazyTensor

from trajsculpt.models.exact_path import EndpointFineMatcher, ExactStepMatcher, FixedRayRouter

__all__ = [
    'MinkUNetDiffCTM', 'MinkUNetDiffCTMAttn', 'MinkUNetDiffCTMExact',
    'MinkGlobalEncMultiScale'
]


class BasicConvolutionBlock(nn.Module):
    def __init__(self, inc, outc, ks=3, stride=1, dilation=1, D=3):
        super().__init__()
        self.net = nn.Sequential(
            ME.MinkowskiConvolution(inc,
                                 outc,
                                 kernel_size=ks,
                                 dilation=dilation,
                                 stride=stride,
                                 dimension=D),
            ME.MinkowskiBatchNorm(outc),
            ME.MinkowskiReLU(inplace=True)
        )

    def forward(self, x):
        out = self.net(x)
        return out


class BasicDeconvolutionBlock(nn.Module):
    def __init__(self, inc, outc, ks=3, stride=1, D=3):
        super().__init__()
        self.net = nn.Sequential(
            ME.MinkowskiConvolutionTranspose(inc,
                                 outc,
                                 kernel_size=ks,
                                 stride=stride,
                                 dimension=D),
            ME.MinkowskiBatchNorm(outc),
            ME.MinkowskiReLU(inplace=True)
        )

    def forward(self, x):
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, inc, outc, ks=3, stride=1, dilation=1, D=3):
        super().__init__()
        self.net = nn.Sequential(
            ME.MinkowskiConvolution(inc,
                                 outc,
                                 kernel_size=ks,
                                 dilation=dilation,
                                 stride=stride,
                                 dimension=D),
            ME.MinkowskiBatchNorm(outc),
            ME.MinkowskiReLU(inplace=True),
            ME.MinkowskiConvolution(outc,
                                 outc,
                                 kernel_size=ks,
                                 dilation=dilation,
                                 stride=1,
                                 dimension=D),
            ME.MinkowskiBatchNorm(outc)
        )

        self.downsample = nn.Sequential() if (inc == outc and stride == 1) else \
            nn.Sequential(
                ME.MinkowskiConvolution(inc, outc, kernel_size=1, dilation=1, stride=stride, dimension=D),
                ME.MinkowskiBatchNorm(outc)
            )

        self.relu = ME.MinkowskiReLU(inplace=True)

    def forward(self, x):
        out = self.relu(self.net(x) + self.downsample(x))
        return out


class MinkGlobalEnc(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        cr = kwargs.get('cr', 1.0)
        in_channels = kwargs.get('in_channels', 3)
        cs = [32, 32, 64, 128, 256, 256, 128, 96, 96]
        cs = [int(cr * x) for x in cs]
        self.embed_dim = cs[-1]
        self.run_up = kwargs.get('run_up', True)
        self.D = kwargs.get('D', 3)
        self.stem = nn.Sequential(
            ME.MinkowskiConvolution(in_channels, cs[0], kernel_size=3, stride=1, dimension=self.D),
            ME.MinkowskiBatchNorm(cs[0]),
            ME.MinkowskiReLU(True),
            ME.MinkowskiConvolution(cs[0], cs[0], kernel_size=3, stride=1, dimension=self.D),
            ME.MinkowskiBatchNorm(cs[0]),
            ME.MinkowskiReLU(inplace=True)
        )

        self.stage1 = nn.Sequential(
            BasicConvolutionBlock(cs[0], cs[0], ks=2, stride=2, dilation=1, D=self.D),
            ResidualBlock(cs[0], cs[1], ks=3, stride=1, dilation=1, D=self.D),
            ResidualBlock(cs[1], cs[1], ks=3, stride=1, dilation=1, D=self.D),
        )

        self.stage2 = nn.Sequential(
            BasicConvolutionBlock(cs[1], cs[1], ks=2, stride=2, dilation=1, D=self.D),
            ResidualBlock(cs[1], cs[2], ks=3, stride=1, dilation=1, D=self.D),
            ResidualBlock(cs[2], cs[2], ks=3, stride=1, dilation=1, D=self.D),
        )

        self.stage3 = nn.Sequential(
            BasicConvolutionBlock(cs[2], cs[2], ks=2, stride=2, dilation=1, D=self.D),
            ResidualBlock(cs[2], cs[3], ks=3, stride=1, dilation=1, D=self.D),
            ResidualBlock(cs[3], cs[3], ks=3, stride=1, dilation=1, D=self.D),
        )

        self.stage4 = nn.Sequential(
            BasicConvolutionBlock(cs[3], cs[3], ks=2, stride=2, dilation=1, D=self.D),
            ResidualBlock(cs[3], cs[4], ks=3, stride=1, dilation=1, D=self.D),
            ResidualBlock(cs[4], cs[4], ks=3, stride=1, dilation=1, D=self.D),
        )

        self.weight_initialization()

    def weight_initialization(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x0 = self.stem(x.sparse())
        x1 = self.stage1(x0)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)

        return x4


class MinkGlobalEncMultiScale(MinkGlobalEnc):
    def forward(self, x):
        x0 = self.stem(x.sparse())
        x1 = self.stage1(x0)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)
        return {"p2": x2, "p3": x3, "p4": x4, "out": x4}


class RadiusCrossAttention(nn.Module):
    def __init__(
        self,
        query_dim,
        key_dim,
        time_dim,
        attn_dim=128,
        heads=4,
        min_k=8,
        max_k=64,
        visibility_gate=False,
        visibility_ratio=0.35,
        visibility_softness=0.10,
    ):
        super().__init__()
        if attn_dim % heads != 0:
            raise ValueError(f"attn_dim={attn_dim} must be divisible by heads={heads}")
        self.heads = int(heads)
        self.head_dim = int(attn_dim // heads)
        self.min_k = int(min_k)
        self.max_k = int(max_k)
        self.visibility_gate = bool(visibility_gate)
        self.visibility_ratio = float(visibility_ratio)
        self.visibility_softness = float(visibility_softness)
        self.query_proj = nn.Linear(query_dim + time_dim * 2, attn_dim)
        self.key_proj = nn.Linear(key_dim, attn_dim)
        self.value_proj = nn.Linear(key_dim, attn_dim)
        self.out_proj = nn.Linear(attn_dim, query_dim)

    @staticmethod
    def visibility_gate_values(distance, radius, ratio, softness):
        """Continuous local-observation gate with no scene- or radius-specific special case."""
        lower = radius * max(0.0, ratio - softness)
        upper = radius * min(1.0, ratio + softness)
        return ((upper - distance) / torch.clamp(upper - lower, min=1e-6)).clamp(0.0, 1.0)

    def forward(self, query_sparse, key_sparse, t_condition, s_condition, radii, scale):
        query_in = torch.cat((query_sparse.F, t_condition, s_condition), dim=-1)
        query_proj = self.query_proj(query_in)
        key_proj = self.key_proj(key_sparse.F)
        value_proj = self.value_proj(key_sparse.F)
        output = torch.zeros((query_sparse.F.shape[0], value_proj.shape[-1]), dtype=value_proj.dtype, device=value_proj.device)
        candidate_counts = []
        empty_ratios = []
        fallback_ratios = []
        saturated_ratios = []
        visibility_means = []
        visibility_blocked_ratios = []
        batch_ids = torch.unique(query_sparse.C[:, 0]).long()
        for batch_id in batch_ids:
            q_mask = query_sparse.C[:, 0].long() == batch_id
            k_mask = key_sparse.C[:, 0].long() == batch_id
            q_index = torch.nonzero(q_mask, as_tuple=False).flatten()
            k_index = torch.nonzero(k_mask, as_tuple=False).flatten()
            if q_index.numel() == 0 or k_index.numel() == 0:
                continue
            q_coord = query_sparse.C[q_index, 1:].float()
            k_coord = key_sparse.C[k_index, 1:].float()
            k_count = min(self.max_k, int(k_index.numel()))
            q_lazy = LazyTensor(q_coord[:, None, :])
            k_lazy = LazyTensor(k_coord[None, :, :])
            dist = ((q_lazy - k_lazy) ** 2).sum(-1)
            nn_local = dist.argKmin(k_count, dim=1)
            nn_index = k_index[nn_local]
            nn_coord = key_sparse.C[nn_index, 1:].float()
            metric_dist = torch.linalg.vector_norm((q_coord[:, None, :] - nn_coord) * scale, dim=-1)
            radius = radii[int(batch_id.item())].to(metric_dist.device)
            within_radius = metric_dist <= radius
            raw_count = within_radius.float().sum(dim=1)
            fallback_ratios.append((raw_count < min(self.min_k, k_count)).float().mean())
            saturated_ratios.append((raw_count >= k_count).float().mean())
            if self.min_k > 0:
                within_radius[:, : min(self.min_k, within_radius.shape[1])] = True
            candidate_counts.append(within_radius.float().sum(dim=1).mean())
            empty_ratios.append((metric_dist[:, 0] > radius).float().mean())

            q = query_proj[q_index].view(-1, self.heads, self.head_dim).transpose(0, 1)
            k = key_proj[nn_index].view(q_index.numel(), k_count, self.heads, self.head_dim).permute(2, 0, 1, 3)
            v = value_proj[nn_index].view(q_index.numel(), k_count, self.heads, self.head_dim).permute(2, 0, 1, 3)
            scores = (q[:, :, None, :] * k).sum(dim=-1) / (self.head_dim ** 0.5)
            scores = scores.masked_fill(~within_radius[None, :, :], -1e4)
            weights = torch.softmax(scores, dim=-1)
            attended = (weights[..., None] * v).sum(dim=2).transpose(0, 1).reshape(q_index.numel(), -1)
            if self.visibility_gate:
                distance_gate = self.visibility_gate_values(
                    metric_dist[:, 0], radius, self.visibility_ratio, self.visibility_softness
                )
                if self.min_k > 0:
                    density_gate = torch.sqrt((raw_count / float(self.min_k)).clamp(0.0, 1.0))
                    local_gate = distance_gate * density_gate
                else:
                    local_gate = distance_gate
                attended = attended * local_gate[:, None]
            else:
                local_gate = torch.ones_like(raw_count)
            visibility_means.append(local_gate.mean())
            visibility_blocked_ratios.append((local_gate <= 1e-6).float().mean())
            output[q_index] = attended
        if candidate_counts:
            candidate_count = torch.stack(candidate_counts).mean()
            empty_ratio = torch.stack(empty_ratios).mean()
            fallback_ratio = torch.stack(fallback_ratios).mean()
            saturated_ratio = torch.stack(saturated_ratios).mean()
            visibility_mean = torch.stack(visibility_means).mean()
            visibility_blocked_ratio = torch.stack(visibility_blocked_ratios).mean()
        else:
            candidate_count = query_sparse.F.new_tensor(0.0)
            empty_ratio = query_sparse.F.new_tensor(1.0)
            fallback_ratio = query_sparse.F.new_tensor(1.0)
            saturated_ratio = query_sparse.F.new_tensor(0.0)
            visibility_mean = query_sparse.F.new_tensor(0.0)
            visibility_blocked_ratio = query_sparse.F.new_tensor(1.0)
        return self.out_proj(output), {
            "candidate_count": candidate_count,
            "empty_ratio": empty_ratio,
            "fallback_ratio": fallback_ratio,
            "saturated_ratio": saturated_ratio,
            "visibility_mean": visibility_mean,
            "visibility_blocked_ratio": visibility_blocked_ratio,
        }


def replace_sparse_features(sparse_tensor, features):
    return ME.SparseTensor(
        features=features,
        coordinate_map_key=sparse_tensor.coordinate_map_key,
        coordinate_manager=sparse_tensor.coordinate_manager,
    )


class MinkUNetDiffCTM(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

        cr = kwargs.get('cr', 1.0)
        in_channels = kwargs.get('in_channels', 3)
        cs = [32, 32, 64, 128, 256, 256, 128, 96, 96]
        cs = [int(cr * x) for x in cs] 
        self.embed_dim = cs[-1]
        self.run_up = kwargs.get('run_up', True)
        self.D = kwargs.get('D', 3)
        self.record_match_distance = bool(kwargs.get('record_match_distance', False))
        self.match_distance_scale = float(kwargs.get('match_distance_scale', 1.0))
        self.last_match_distance_stats = {}
        self.stem = nn.Sequential(
            ME.MinkowskiConvolution(in_channels, cs[0], kernel_size=3, stride=1, dimension=self.D),
            ME.MinkowskiBatchNorm(cs[0]),
            ME.MinkowskiReLU(True),
            ME.MinkowskiConvolution(cs[0], cs[0], kernel_size=3, stride=1, dimension=self.D),
            ME.MinkowskiBatchNorm(cs[0]),
            ME.MinkowskiReLU(inplace=True)
        )

        # Stage1 temp embed proj and conv
        self.latent_stage1 = nn.Sequential(
            nn.Linear(cs[4], cs[4]),              
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[4], cs[4]),
        )

        self.latemp_stage1 = nn.Sequential(
            nn.Linear(cs[4] * 3, cs[4]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[4], cs[0]),
        )

        self.stage1_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )
        self.stage1_s_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )

        self.stage1 = nn.Sequential(
            BasicConvolutionBlock(cs[0], cs[0], ks=2, stride=2, dilation=1, D=self.D),
            ResidualBlock(cs[0], cs[1], ks=3, stride=1, dilation=1, D=self.D),
            ResidualBlock(cs[1], cs[1], ks=3, stride=1, dilation=1, D=self.D),
        )

        # Stage2 temp embed proj and conv
        self.latent_stage2 = nn.Sequential(
            nn.Linear(cs[4], cs[4]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[4], cs[4]),
        )

        self.latemp_stage2 = nn.Sequential(
            nn.Linear(cs[4] * 3, cs[4]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[4], cs[1]),
        )

        self.stage2_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )
        self.stage2_s_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )

        self.stage2 = nn.Sequential(
            BasicConvolutionBlock(cs[1], cs[1], ks=2, stride=2, dilation=1, D=self.D),
            ResidualBlock(cs[1], cs[2], ks=3, stride=1, dilation=1, D=self.D),
            ResidualBlock(cs[2], cs[2], ks=3, stride=1, dilation=1, D=self.D)
        )

        # Stage3 temp embed proj and conv
        self.latent_stage3 = nn.Sequential(
            nn.Linear(cs[4], cs[4]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[4], cs[4]),
        )

        self.latemp_stage3 = nn.Sequential(
            nn.Linear(cs[4] * 3, cs[4]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[4], cs[2]),
        )

        self.stage3_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )
        self.stage3_s_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )

        self.stage3 = nn.Sequential(
            BasicConvolutionBlock(cs[2], cs[2], ks=2, stride=2, dilation=1, D=self.D),
            ResidualBlock(cs[2], cs[3], ks=3, stride=1, dilation=1, D=self.D),
            ResidualBlock(cs[3], cs[3], ks=3, stride=1, dilation=1, D=self.D),
        )

        # Stage4 temp embed proj and conv
        self.latent_stage4 = nn.Sequential(
            nn.Linear(cs[4], cs[4]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[4], cs[4]),              
        )

        self.latemp_stage4 = nn.Sequential(
            nn.Linear(cs[4] * 3, cs[4]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[4], cs[3]),
        )

        self.stage4_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )
        self.stage4_s_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )

        self.stage4 = nn.Sequential(
            BasicConvolutionBlock(cs[3], cs[3], ks=2, stride=2, dilation=1, D=self.D),
            ResidualBlock(cs[3], cs[4], ks=3, stride=1, dilation=1, D=self.D),
            ResidualBlock(cs[4], cs[4], ks=3, stride=1, dilation=1, D=self.D),
        )

        # Up1 temp embed proj and conv
        self.latent_up1 = nn.Sequential(
            nn.Linear(cs[4], cs[4]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[4], cs[4]),
        )

        self.latemp_up1 = nn.Sequential(
            nn.Linear(cs[4] * 3, cs[4]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[4], cs[4]),
        )

        self.up1_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )
        self.up1_s_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )

        self.up1 = nn.ModuleList([
            BasicDeconvolutionBlock(cs[4], cs[5], ks=2, stride=2, D=self.D),
            nn.Sequential(
                ResidualBlock(cs[5] + cs[3], cs[5], ks=3, stride=1,
                              dilation=1, D=self.D),
                ResidualBlock(cs[5], cs[5], ks=3, stride=1, dilation=1, D=self.D),
            )
        ])

        # Up2 temp embed proj and conv
        self.latent_up2 = nn.Sequential(
            nn.Linear(cs[4], cs[4]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[4], cs[4]),
        )

        self.latemp_up2 = nn.Sequential(
            nn.Linear(cs[4] * 3, cs[5]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[5], cs[5]),
        )

        self.up2_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )
        self.up2_s_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )

        self.up2 = nn.ModuleList([
            BasicDeconvolutionBlock(cs[5], cs[6], ks=2, stride=2, D=self.D),
            nn.Sequential(
                ResidualBlock(cs[6] + cs[2], cs[6], ks=3, stride=1,
                              dilation=1, D=self.D),
                ResidualBlock(cs[6], cs[6], ks=3, stride=1, dilation=1, D=self.D),
            )
        ])

        # Up3 temp embed proj and conv
        self.latent_up3 = nn.Sequential(
            nn.Linear(cs[4], cs[4]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[4], cs[4]),
        )

        self.latemp_up3 = nn.Sequential(
            nn.Linear(cs[4] * 3, cs[6]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[6], cs[6]),
        )

        self.up3_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )
        self.up3_s_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )

        self.up3 = nn.ModuleList([
            BasicDeconvolutionBlock(cs[6], cs[7], ks=2, stride=2, D=self.D),
            nn.Sequential(
                ResidualBlock(cs[7] + cs[1], cs[7], ks=3, stride=1,
                              dilation=1, D=self.D),
                ResidualBlock(cs[7], cs[7], ks=3, stride=1, dilation=1, D=self.D),
            )
        ])

        # Up4 temp embed proj and conv
        self.latent_up4 = nn.Sequential(
            nn.Linear(cs[4], cs[4]),              
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[4], cs[4]),
        )

        self.latemp_up4 = nn.Sequential(
            nn.Linear(cs[4] * 3, cs[7]),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(cs[7], cs[7]),
        )

        self.up4_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )
        self.up4_s_temp  = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.embed_dim, cs[4]),
        )

        self.up4 = nn.ModuleList([
            BasicDeconvolutionBlock(cs[7], cs[8], ks=2, stride=2, D=self.D),
            nn.Sequential(
                ResidualBlock(cs[8] + cs[0], cs[8], ks=3, stride=1,
                              dilation=1, D=self.D),
                ResidualBlock(cs[8], cs[8], ks=3, stride=1, dilation=1, D=self.D),
            )
        ])

        self.last  = nn.Sequential(
            nn.Linear(cs[8], 20),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(20, 3),
        )

        self.weight_initialization()

    def weight_initialization(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def get_timestep_embedding(self, timesteps):
        assert len(timesteps.shape) == 1 

        half_dim = self.embed_dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(0, half_dim, device=timesteps.device, dtype=torch.float32) * -emb)
        emb = timesteps[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if self.embed_dim % 2 == 1:  # zero pad
            emb = nn.functional.pad(emb, (0, 1), "constant", 0)
        assert emb.shape == torch.Size([timesteps.shape[0], self.embed_dim])
        return emb

    def match_part_to_full(
        self,
        x_full,
        x_part,
        layer_name=None,
        visibility_radii=None,
        visibility_ratio=0.35,
        visibility_softness=0.10,
    ):
        full_c = x_full.C.clone().float()
        part_c = x_part.C.clone().float()

        # hash batch coord
        max_coord = full_c.max()
        full_c[:,0] *= max_coord * 2.
        part_c[:,0] *= max_coord * 2.

        f_coord = LazyTensor(full_c[:,None,:])
        p_coord = LazyTensor(part_c[None,:,:])

        dist_fp = ((f_coord - p_coord)**2).sum(-1)
        match_feats = dist_fp.argKmin(1,dim=1)[:,0]
        matched_c = x_part.C[match_feats, 1:].float()
        distance = torch.linalg.vector_norm(
            (x_full.C[:, 1:].float() - matched_c) * self.match_distance_scale,
            dim=-1,
        )
        features = x_part.F[match_feats]
        local_gate = None
        if visibility_radii is not None:
            batch_index = x_full.C[:, 0].long()
            local_radius = visibility_radii[batch_index].to(distance.device)
            local_gate = RadiusCrossAttention.visibility_gate_values(
                distance, local_radius, visibility_ratio, visibility_softness
            )
            features = features * local_gate[:, None]
        if self.record_match_distance and layer_name is not None:
            detached_distance = distance.detach()
            self.last_match_distance_stats[layer_name] = {
                'p50': torch.quantile(detached_distance, 0.50),
                'mean': detached_distance.mean(),
                'p90': torch.quantile(detached_distance, 0.90),
                'p99': torch.quantile(detached_distance, 0.99),
            }
            if local_gate is not None:
                self.last_match_distance_stats[layer_name].update({
                    'visibility_mean': local_gate.detach().mean(),
                    'visibility_blocked_ratio': (local_gate.detach() <= 1e-6).float().mean(),
                })

        return features

    def expand_time_condition(self, condition, sparse_tensor):
        batch_temp = torch.unique(sparse_tensor.C[:, 0], return_counts=True)[1]
        return torch.repeat_interleave(condition, batch_temp, dim=0).to(dtype=sparse_tensor.F.dtype)

    def forward(self, x, x_sparse, part_feats, t, s=None):
        self.last_match_distance_stats = {}
        temp_emb = self.get_timestep_embedding(t)
        if s is None:
            s_emb = torch.zeros_like(temp_emb)
        else:
            s_emb = self.get_timestep_embedding(s)

        x0 = self.stem(x_sparse)
        match0 = self.match_part_to_full(x0, part_feats, 'stage1')
        p0 = self.latent_stage1(match0) 
        t0 = self.expand_time_condition(self.stage1_temp(temp_emb), x0)
        s0 = self.expand_time_condition(self.stage1_s_temp(s_emb), x0)
        w0 = self.latemp_stage1(torch.cat((p0, t0, s0), -1))

        x1 = self.stage1(x0*w0)
        match1 = self.match_part_to_full(x1, part_feats, 'stage2')
        p1 = self.latent_stage2(match1) 
        t1 = self.expand_time_condition(self.stage2_temp(temp_emb), x1)
        s1 = self.expand_time_condition(self.stage2_s_temp(s_emb), x1)
        w1 = self.latemp_stage2(torch.cat((p1, t1, s1), -1))

        x2 = self.stage2(x1*w1)
        match2 = self.match_part_to_full(x2, part_feats, 'stage3')
        p2 = self.latent_stage3(match2) 
        t2 = self.expand_time_condition(self.stage3_temp(temp_emb), x2)
        s2 = self.expand_time_condition(self.stage3_s_temp(s_emb), x2)
        w2 = self.latemp_stage3(torch.cat((p2, t2, s2), -1))

        x3 = self.stage3(x2*w2)
        match3 = self.match_part_to_full(x3, part_feats, 'stage4')
        p3 = self.latent_stage4(match3) 
        t3 = self.expand_time_condition(self.stage4_temp(temp_emb), x3)
        s3 = self.expand_time_condition(self.stage4_s_temp(s_emb), x3)
        w3 = self.latemp_stage4(torch.cat((p3, t3, s3), -1))

        x4 = self.stage4(x3*w3)
        match4 = self.match_part_to_full(x4, part_feats, 'up1')
        p4 = self.latent_up1(match4) 
        t4 = self.expand_time_condition(self.up1_temp(temp_emb), x4)
        s4 = self.expand_time_condition(self.up1_s_temp(s_emb), x4)
        w4 = self.latemp_up1(torch.cat((p4, t4, s4), -1))

        y1 = self.up1[0](x4*w4)
        y1 = ME.cat(y1, x3)
        y1 = self.up1[1](y1)
        match5 = self.match_part_to_full(y1, part_feats, 'up2')
        p5 = self.latent_up2(match5) 
        t5 = self.expand_time_condition(self.up2_temp(temp_emb), y1)
        s5 = self.expand_time_condition(self.up2_s_temp(s_emb), y1)
        w5 = self.latemp_up2(torch.cat((p5, t5, s5), -1))

        y2 = self.up2[0](y1*w5)
        y2 = ME.cat(y2, x2)
        y2 = self.up2[1](y2)
        match6 = self.match_part_to_full(y2, part_feats, 'up3')
        p6 = self.latent_up3(match6) 
        t6 = self.expand_time_condition(self.up3_temp(temp_emb), y2)
        s6 = self.expand_time_condition(self.up3_s_temp(s_emb), y2)
        w6 = self.latemp_up3(torch.cat((p6, t6, s6), -1))

        y3 = self.up3[0](y2*w6)
        y3 = ME.cat(y3, x1)
        y3 = self.up3[1](y3)
        match7 = self.match_part_to_full(y3, part_feats, 'up4')
        p7 = self.latent_up4(match7) 
        t7 = self.expand_time_condition(self.up4_temp(temp_emb), y3)
        s7 = self.expand_time_condition(self.up4_s_temp(s_emb), y3)
        w7 = self.latemp_up4(torch.cat((p7, t7, s7), -1))
        
        y4 = self.up4[0](y3*w7)
        y4 = ME.cat(y4, x0)
        y4 = self.up4[1](y4)
         
        return self.last(y4.slice(x).F)


class MinkUNetDiffCTMAttn(MinkUNetDiffCTM):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.attn_layers = tuple(str(layer) for layer in kwargs.get('attn_layers', ('x3', 'x4')))
        unsupported = sorted(set(self.attn_layers) - {'x3', 'x4'})
        if unsupported:
            raise ValueError(f"Unsupported CTM attention layer(s): {unsupported}; only x3 and x4 are supported")
        self.attn_scale = float(kwargs.get('attn_scale', self.match_distance_scale))
        attn_dim = int(kwargs.get('attn_dim', 128))
        attn_heads = int(kwargs.get('attn_heads', 4))
        attn_min_k = int(kwargs.get('attn_min_k', 8))
        attn_max_k = int(kwargs.get('attn_max_k', 64))
        self.use_local_closest = bool(kwargs.get('attn_use_local_closest', True))
        self.visibility_gate = bool(kwargs.get('attn_visibility_gate', False))
        self.visibility_ratio = float(kwargs.get('attn_visibility_ratio', 0.35))
        self.visibility_softness = float(kwargs.get('attn_visibility_softness', 0.10))
        self.last_attention_stats = {}
        if 'x3' in self.attn_layers:
            self.attn_x3 = RadiusCrossAttention(
                query_dim=128,
                key_dim=128,
                time_dim=256,
                attn_dim=attn_dim,
                heads=attn_heads,
                min_k=attn_min_k,
                max_k=attn_max_k,
                visibility_gate=self.visibility_gate,
                visibility_ratio=self.visibility_ratio,
                visibility_softness=self.visibility_softness,
            )
        else:
            self.attn_x3 = None
        if 'x4' in self.attn_layers:
            self.attn_x4 = RadiusCrossAttention(
                query_dim=256,
                key_dim=256,
                time_dim=256,
                attn_dim=attn_dim,
                heads=attn_heads,
                min_k=attn_min_k,
                max_k=attn_max_k,
                visibility_gate=self.visibility_gate,
                visibility_ratio=self.visibility_ratio,
                visibility_softness=self.visibility_softness,
            )
        else:
            self.attn_x4 = None

    def record_attention_stats(self, layer_name, query_sparse, key_sparse, radius, stats):
        self.last_attention_stats[layer_name] = {
            'candidate_count': stats['candidate_count'].detach(),
            'empty_ratio': stats['empty_ratio'].detach(),
            'fallback_ratio': stats['fallback_ratio'].detach(),
            'saturated_ratio': stats['saturated_ratio'].detach(),
            'visibility_mean': stats['visibility_mean'].detach(),
            'visibility_blocked_ratio': stats['visibility_blocked_ratio'].detach(),
            'radius': radius.detach().float().mean(),
            'query_count': query_sparse.F.new_tensor(float(query_sparse.F.shape[0])),
            'key_count': key_sparse.F.new_tensor(float(key_sparse.F.shape[0])),
        }

    def apply_radius_attention(self, layer_name, query_sparse, key_sparse, t_condition, s_condition, radius):
        module = self.attn_x3 if layer_name == 'x3' else self.attn_x4
        if module is None:
            return query_sparse
        context, stats = module(query_sparse, key_sparse, t_condition, s_condition, radius, self.attn_scale)
        self.record_attention_stats(layer_name, query_sparse, key_sparse, radius, stats)
        return replace_sparse_features(query_sparse, query_sparse.F + context)

    def match_visible(self, query_sparse, key_sparse, layer_name, radius):
        return self.match_part_to_full(
            query_sparse,
            key_sparse,
            layer_name,
            visibility_radii=radius if self.visibility_gate else None,
            visibility_ratio=self.visibility_ratio,
            visibility_softness=self.visibility_softness,
        )

    def forward(self, x, x_sparse, part_feats, t, s=None, radius=None):
        if not isinstance(part_feats, dict):
            raise TypeError("MinkUNetDiffCTMAttn requires multi-scale partial features with keys p3/p4/out")
        self.last_match_distance_stats = {}
        self.last_attention_stats = {}
        temp_emb = self.get_timestep_embedding(t)
        if s is None:
            s_emb = torch.zeros_like(temp_emb)
        else:
            s_emb = self.get_timestep_embedding(s)
        if radius is None:
            radius = torch.ones_like(t, dtype=torch.float32)
        radius = radius.to(device=temp_emb.device, dtype=torch.float32)
        part_out = part_feats.get('out', part_feats['p4'])

        x0 = self.stem(x_sparse)
        if self.use_local_closest:
            match0 = self.match_visible(x0, part_out, 'stage1', radius)
        else:
            match0 = x0.F.new_zeros((x0.F.shape[0], 256))
        p0 = self.latent_stage1(match0)
        t0 = self.expand_time_condition(self.stage1_temp(temp_emb), x0)
        s0 = self.expand_time_condition(self.stage1_s_temp(s_emb), x0)
        w0 = self.latemp_stage1(torch.cat((p0, t0, s0), -1))

        x1 = self.stage1(x0*w0)
        if self.use_local_closest:
            match1 = self.match_visible(x1, part_out, 'stage2', radius)
        else:
            match1 = x1.F.new_zeros((x1.F.shape[0], 256))
        p1 = self.latent_stage2(match1)
        t1 = self.expand_time_condition(self.stage2_temp(temp_emb), x1)
        s1 = self.expand_time_condition(self.stage2_s_temp(s_emb), x1)
        w1 = self.latemp_stage2(torch.cat((p1, t1, s1), -1))

        x2 = self.stage2(x1*w1)
        if self.use_local_closest:
            match2 = self.match_visible(x2, part_out, 'stage3', radius)
        else:
            match2 = x2.F.new_zeros((x2.F.shape[0], 256))
        p2 = self.latent_stage3(match2)
        t2 = self.expand_time_condition(self.stage3_temp(temp_emb), x2)
        s2 = self.expand_time_condition(self.stage3_s_temp(s_emb), x2)
        w2 = self.latemp_stage3(torch.cat((p2, t2, s2), -1))

        x3 = self.stage3(x2*w2)
        t3 = self.expand_time_condition(self.stage4_temp(temp_emb), x3)
        s3 = self.expand_time_condition(self.stage4_s_temp(s_emb), x3)
        if 'x3' in self.attn_layers:
            x3 = self.apply_radius_attention('x3', x3, part_feats['p3'], t3, s3, radius)
        if self.use_local_closest:
            match3 = self.match_visible(x3, part_out, 'stage4', radius)
        else:
            match3 = x3.F.new_zeros((x3.F.shape[0], 256))
        p3 = self.latent_stage4(match3)
        w3 = self.latemp_stage4(torch.cat((p3, t3, s3), -1))

        x4 = self.stage4(x3*w3)
        t4 = self.expand_time_condition(self.up1_temp(temp_emb), x4)
        s4 = self.expand_time_condition(self.up1_s_temp(s_emb), x4)
        if 'x4' in self.attn_layers:
            x4 = self.apply_radius_attention('x4', x4, part_feats['p4'], t4, s4, radius)
        if self.use_local_closest:
            match4 = self.match_visible(x4, part_out, 'up1', radius)
        else:
            match4 = x4.F.new_zeros((x4.F.shape[0], 256))
        p4 = self.latent_up1(match4)
        w4 = self.latemp_up1(torch.cat((p4, t4, s4), -1))

        y1 = self.up1[0](x4*w4)
        y1 = ME.cat(y1, x3)
        y1 = self.up1[1](y1)
        if self.use_local_closest:
            match5 = self.match_visible(y1, part_out, 'up2', radius)
        else:
            match5 = y1.F.new_zeros((y1.F.shape[0], 256))
        p5 = self.latent_up2(match5)
        t5 = self.expand_time_condition(self.up2_temp(temp_emb), y1)
        s5 = self.expand_time_condition(self.up2_s_temp(s_emb), y1)
        w5 = self.latemp_up2(torch.cat((p5, t5, s5), -1))

        y2 = self.up2[0](y1*w5)
        y2 = ME.cat(y2, x2)
        y2 = self.up2[1](y2)
        if self.use_local_closest:
            match6 = self.match_visible(y2, part_out, 'up3', radius)
        else:
            match6 = y2.F.new_zeros((y2.F.shape[0], 256))
        p6 = self.latent_up3(match6)
        t6 = self.expand_time_condition(self.up3_temp(temp_emb), y2)
        s6 = self.expand_time_condition(self.up3_s_temp(s_emb), y2)
        w6 = self.latemp_up3(torch.cat((p6, t6, s6), -1))

        y3 = self.up3[0](y2*w6)
        y3 = ME.cat(y3, x1)
        y3 = self.up3[1](y3)
        if self.use_local_closest:
            match7 = self.match_visible(y3, part_out, 'up4', radius)
        else:
            match7 = y3.F.new_zeros((y3.F.shape[0], 256))
        p7 = self.latent_up4(match7)
        t7 = self.expand_time_condition(self.up4_temp(temp_emb), y3)
        s7 = self.expand_time_condition(self.up4_s_temp(s_emb), y3)
        w7 = self.latemp_up4(torch.cat((p7, t7, s7), -1))

        y4 = self.up4[0](y3*w7)
        y4 = ME.cat(y4, x0)
        y4 = self.up4[1](y4)

        return self.last(y4.slice(x).F)


class MinkUNetDiffCTMExact(MinkUNetDiffCTMAttn):
    """One sparse U-Net forward with an exact-gap shared recurrent condition path."""

    def __init__(self, **kwargs):
        kwargs = dict(kwargs)
        kwargs["attn_layers"] = ()
        kwargs["attn_use_local_closest"] = True
        super().__init__(**kwargs)
        router = FixedRayRouter(
            height=int(kwargs.get("exact_ray_height", 64)),
            width=int(kwargs.get("exact_ray_width", 2048)),
            fov_up=float(kwargs.get("exact_ray_fov_up", 3.0)),
            fov_down=float(kwargs.get("exact_ray_fov_down", -25.0)),
            surface_margin=float(kwargs.get("exact_ray_surface_margin", 0.30)),
            softness=float(kwargs.get("exact_ray_softness", 0.10)),
            enabled=bool(kwargs.get("exact_enable_router", True)),
        )
        self.exact_matcher = ExactStepMatcher(
            query_dim=128,
            key_dim=128,
            hidden_dim=int(kwargs.get("exact_hidden_dim", 128)),
            pair_dim=int(kwargs.get("exact_pair_dim", 128)),
            candidate_k=int(kwargs.get("exact_candidate_k", 8)),
            metric_scale=float(kwargs.get("match_distance_scale", 0.05)),
            step_limit=float(kwargs.get("exact_step_limit", 2.0)),
            router=router,
        )
        self.fine_matcher = EndpointFineMatcher(
            query_dim=96,
            key_dim=64,
            pair_dim=int(kwargs.get("exact_pair_dim", 128)),
            candidate_k=int(kwargs.get("exact_fine_k", 4)),
            metric_scale=float(kwargs.get("match_distance_scale", 0.05)),
            correction_limit=float(kwargs.get("exact_fine_limit", 0.5)),
            router=router,
        )
        self.last_path_aux = None
        self.exact_enable_fine = bool(kwargs.get("exact_enable_fine", True))
        self.exact_use_static_nn = bool(kwargs.get("exact_use_static_nn", False))

    @staticmethod
    def global_condition(query_sparse, key_sparse):
        output = key_sparse.F.new_zeros((query_sparse.F.shape[0], key_sparse.F.shape[-1]))
        for batch_id in torch.unique(query_sparse.C[:, 0]).long():
            q_mask = query_sparse.C[:, 0].long() == batch_id
            k_mask = key_sparse.C[:, 0].long() == batch_id
            if bool(k_mask.any()):
                output[q_mask] = key_sparse.F[k_mask].mean(dim=0)
        return output

    def match_visible(self, query_sparse, key_sparse, layer_name, radius):
        del layer_name, radius
        return self.global_condition(query_sparse, key_sparse)

    def stage_condition(self, query_sparse, key_sparse, layer_name):
        if self.exact_use_static_nn:
            return self.match_part_to_full(query_sparse, key_sparse, layer_name)
        return self.global_condition(query_sparse, key_sparse)

    def forward(
        self,
        x,
        x_sparse,
        part_feats,
        t,
        s=None,
        radius=None,
        micro_timesteps=None,
        micro_lengths=None,
        raw_partial=None,
        mean=None,
        std=None,
        return_aux=False,
    ):
        del radius
        if not isinstance(part_feats, dict) or not {"p2", "p3", "p4"}.issubset(part_feats):
            raise TypeError("exact path model requires partial p2/p3/p4 features")
        if any(value is None for value in (micro_timesteps, micro_lengths, raw_partial, mean, std)):
            raise ValueError(
                "exact path model requires micro timetable, lengths, raw partial, mean, and std"
            )
        temp_emb = self.get_timestep_embedding(t)
        s_emb = torch.zeros_like(temp_emb) if s is None else self.get_timestep_embedding(s)
        part_out = part_feats["p4"]

        x0 = self.stem(x_sparse)
        match0 = self.stage_condition(x0, part_out, "stage1")
        p0 = self.latent_stage1(match0)
        t0 = self.expand_time_condition(self.stage1_temp(temp_emb), x0)
        s0 = self.expand_time_condition(self.stage1_s_temp(s_emb), x0)
        w0 = self.latemp_stage1(torch.cat((p0, t0, s0), -1))

        x1 = self.stage1(x0 * w0)
        match1 = self.stage_condition(x1, part_out, "stage2")
        p1 = self.latent_stage2(match1)
        t1 = self.expand_time_condition(self.stage2_temp(temp_emb), x1)
        s1 = self.expand_time_condition(self.stage2_s_temp(s_emb), x1)
        w1 = self.latemp_stage2(torch.cat((p1, t1, s1), -1))

        x2 = self.stage2(x1 * w1)
        match2 = self.stage_condition(x2, part_out, "stage3")
        p2 = self.latent_stage3(match2)
        t2 = self.expand_time_condition(self.stage3_temp(temp_emb), x2)
        s2 = self.expand_time_condition(self.stage3_s_temp(s_emb), x2)
        w2 = self.latemp_stage3(torch.cat((p2, t2, s2), -1))

        x3 = self.stage3(x2 * w2)
        path_context, path_aux = self.exact_matcher(
            x3, part_feats["p3"], raw_partial, micro_timesteps, micro_lengths, mean, std
        )
        x3 = replace_sparse_features(x3, x3.F + path_context)
        match3 = self.stage_condition(x3, part_out, "stage4")
        p3 = self.latent_stage4(match3)
        t3 = self.expand_time_condition(self.stage4_temp(temp_emb), x3)
        s3 = self.expand_time_condition(self.stage4_s_temp(s_emb), x3)
        w3 = self.latemp_stage4(torch.cat((p3, t3, s3), -1))

        x4 = self.stage4(x3 * w3)
        match4 = self.stage_condition(x4, part_out, "up1")
        p4 = self.latent_up1(match4)
        t4 = self.expand_time_condition(self.up1_temp(temp_emb), x4)
        s4 = self.expand_time_condition(self.up1_s_temp(s_emb), x4)
        w4 = self.latemp_up1(torch.cat((p4, t4, s4), -1))

        y1 = self.up1[0](x4 * w4)
        y1 = ME.cat(y1, x3)
        y1 = self.up1[1](y1)
        match5 = self.stage_condition(y1, part_out, "up2")
        p5 = self.latent_up2(match5)
        t5 = self.expand_time_condition(self.up2_temp(temp_emb), y1)
        s5 = self.expand_time_condition(self.up2_s_temp(s_emb), y1)
        w5 = self.latemp_up2(torch.cat((p5, t5, s5), -1))

        y2 = self.up2[0](y1 * w5)
        y2 = ME.cat(y2, x2)
        y2 = self.up2[1](y2)
        match6 = self.stage_condition(y2, part_out, "up3")
        p6 = self.latent_up3(match6)
        t6 = self.expand_time_condition(self.up3_temp(temp_emb), y2)
        s6 = self.expand_time_condition(self.up3_s_temp(s_emb), y2)
        w6 = self.latemp_up3(torch.cat((p6, t6, s6), -1))

        y3 = self.up3[0](y2 * w6)
        y3 = ME.cat(y3, x1)
        y3 = self.up3[1](y3)
        match7 = self.stage_condition(y3, part_out, "up4")
        p7 = self.latent_up4(match7)
        t7 = self.expand_time_condition(self.up4_temp(temp_emb), y3)
        s7 = self.expand_time_condition(self.up4_s_temp(s_emb), y3)
        w7 = self.latemp_up4(torch.cat((p7, t7, s7), -1))

        y4 = self.up4[0](y3 * w7)
        y4 = ME.cat(y4, x0)
        y4 = self.up4[1](y4)
        base_delta = self.last(y4.F)
        fine_delta = (
            self.fine_matcher(
                y4, part_feats["p2"], raw_partial, base_delta, mean, std
            )
            if self.exact_enable_fine
            else base_delta.new_zeros(base_delta.shape)
        )
        sparse_delta = replace_sparse_features(y4, base_delta + fine_delta)
        output = sparse_delta.slice(x).F
        if return_aux:
            return output, path_aux
        return output
