"""3D U-Net (Cicek et al., 2016) with the blocks of wolny/pytorch-3dunet; output x**2 for positivity."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import baselines_common as bc


def _num_groups(channels, num_groups=8):
    """Largest divisor of `channels` that is <= `num_groups`."""
    g = min(num_groups, channels)
    while channels % g != 0:
        g -= 1
    return g


class SingleConv(nn.Sequential):
    """GroupNorm -> Conv3d -> ReLU."""

    def __init__(self, in_ch, out_ch, kernel_size=3, num_groups=8):
        super().__init__()
        self.add_module("groupnorm", nn.GroupNorm(_num_groups(in_ch, num_groups), in_ch))
        self.add_module("conv", nn.Conv3d(in_ch, out_ch, kernel_size,
                                         padding=kernel_size // 2, bias=False))
        self.add_module("ReLU", nn.ReLU(inplace=True))


class DoubleConv(nn.Sequential):
    """Two SingleConv."""

    def __init__(self, in_ch, out_ch, encoder, kernel_size=3, num_groups=8):
        super().__init__()
        if encoder:
            conv1_in, conv1_out = in_ch, max(out_ch // 2, in_ch)
            conv2_in, conv2_out = conv1_out, out_ch
        else:
            conv1_in, conv1_out = in_ch, out_ch
            conv2_in, conv2_out = out_ch, out_ch
        self.add_module("SingleConv1", SingleConv(conv1_in, conv1_out, kernel_size, num_groups))
        self.add_module("SingleConv2", SingleConv(conv2_in, conv2_out, kernel_size, num_groups))


class UNet3D(nn.Module):
    """3D U-Net; in_channels = 5 (level four) or 21 (with the 16 coarse intensities), out_channels = 16."""

    def __init__(self, in_channels, out_channels=16, features=16, depth=3,
                 out_transform="square", num_groups=8):
        super().__init__()
        self.depth = depth
        self.out_transform = out_transform
        chs = [features * (2 ** i) for i in range(depth + 1)]  # e.g. [38,76,152,304]

        self.inc = DoubleConv(in_channels, chs[0], encoder=True, num_groups=num_groups)
        self.downs = nn.ModuleList(
            [DoubleConv(chs[i], chs[i + 1], encoder=True, num_groups=num_groups)
             for i in range(depth)]
        )
        self.pool = nn.MaxPool3d(2)
        self.ups = nn.ModuleList(
            [DoubleConv(chs[i + 1] + chs[i], chs[i], encoder=False, num_groups=num_groups)
             for i in reversed(range(depth))]
        )
        self.outc = nn.Conv3d(chs[0], out_channels, 1)

    def forward(self, x):
        skips = []
        x = self.inc(x)
        skips.append(x)
        for down in self.downs:
            x = down(self.pool(x))
            skips.append(x)
        # skips = [s0, s1, ..., s_depth]; s_depth is the bottleneck
        x = skips[-1]
        for i, up in enumerate(self.ups):
            skip = skips[self.depth - 1 - i]
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = up(torch.cat([x, skip], dim=1))
        x = self.outc(x)
        if self.out_transform == "square":
            x = x ** 2
        return x



# ------------- MIONet flat arrays <-> U-Net (N, C, gx, gy, gz) tensors -------------
def coord_channels(level):
    """(x, y, z) as a (1, 3, gx, gy, gz) tensor."""
    c = np.transpose(bc.level_coords(level), (3, 0, 1, 2))[None]
    return torch.from_numpy(np.ascontiguousarray(c))


def fields_to_unet(kappa_flat, T_flat, level):
    """(N, npoints) kappa/T -> (N, 1, gx, gy, gz) each."""
    gx, gy, gz = bc.GRID[level]
    N = len(kappa_flat)
    k = torch.tensor(kappa_flat.reshape(N, 1, gx, gy, gz), dtype=torch.float32, device="cpu")
    T = torch.tensor(T_flat.reshape(N, 1, gx, gy, gz), dtype=torch.float32, device="cpu")
    return k, T


def I_to_unet(Is_flat, level):
    """(N, 16*npoints) ordinate-major -> (N, 16, gx, gy, gz)."""
    gx, gy, gz = bc.GRID[level]
    return torch.tensor(Is_flat.reshape(len(Is_flat), bc.NS, gx, gy, gz), dtype=torch.float32, device="cpu")


def unet_to_I_flat(pred_tensor):
    """(N, 16, gx, gy, gz) -> (N, 16*npoints) ordinate-major."""
    N = pred_tensor.shape[0]
    return pred_tensor.reshape(N, bc.NS, -1).reshape(N, -1).cpu().numpy()


def in_channels(level):
    """5 for the coarsest level, 21 for the coarse-conditioned levels."""
    return 3 + 2 + (0 if bc.PREV[level] is None else bc.NS)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
