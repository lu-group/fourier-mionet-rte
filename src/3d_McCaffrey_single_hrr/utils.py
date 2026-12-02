"""Utilities for the 3D McCaffrey fire: data, nested levels, metrics and logging.

Levels ("four" coarsest ... "one" finest):
    four  30 x 30 x 30  over [-1.5, 1.5]^2 x [0, 3]
    three 24 x 24 x 40  over [-0.6, 0.6]^2 x [0, 2]
    two   40 x 40 x 40  over [-0.5, 0.5]^2 x [0, 1]
    one   48 x 48 x 80  over [-0.3, 0.3]^2 x [0, 1]
"""
import sys
from math import exp

import numpy as np
import scipy
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split


def data_preprocess(X_train, I_train, X_test, I_test, scale_param=1, scale_type="constant"):
    assert scale_type == "constant"
    print(X_train[0].max(), X_train[1].max(), X_train[-1].max(), I_train.max())
    T_scaler = 0.3*1500.0**4
    scaler = scipy.constants.Stefan_Boltzmann*(1500.0**4)/50
    X_train = (X_train[0] * scale_param, (X_train[1] ** 4 / T_scaler) * scale_param, X_train[-1])
    X_test = (X_test[0] * scale_param, (X_test[1] ** 4 / T_scaler) * scale_param, X_test[-1])
    I_train *= scale_param / scaler
    I_test *= scale_param / scaler
    k_scaler = None
    print(X_train[0].max(), X_train[1].max(), X_train[-1].max(), I_train.max())
    return X_train, I_train, X_test, I_test, T_scaler, k_scaler, scaler


def preprocess_data(nktrain, nktest, Xs_train, Is_train, Xs_test, Is_test, isPCA=False, n_pca=0):
    assert not isPCA
    (X_branch1_train, X_branch2_train, X_trunk_train), Is_train, (X_branch1_test, X_branch2_test, X_trunk_test), Is_test = Xs_train, Is_train, Xs_test, Is_test
    X_train, I_train, X_test, I_test = (X_branch1_train[:nktrain, :], X_branch2_train[:nktrain, :], X_trunk_train[:]), Is_train[:nktrain, :],(X_branch1_test[:nktest, :], X_branch2_test[:nktest, :], X_trunk_test[:]), Is_test[:nktest, :]
    print(X_train[1].shape, X_test[1].shape, I_train.shape, I_test.shape)
    X_train, I_train, X_test, I_test, T_scaler, k_scaler, scaler = data_preprocess(X_train, I_train, X_test, I_test, scale_type="constant")
    return X_train, I_train, X_test, I_test, T_scaler, k_scaler, scaler


MESH_CELL_CENTERS = "../../data/meshCellCenters.txt"
LEVELS = ["four", "three", "two", "one"]
SHAPES = {"four": (30, 30, 30), "three": (24, 24, 40), "two": (40, 40, 40), "one": (48, 48, 80)}
PREV = {"four": None, "three": "four", "two": "three", "one": "two"}
NS = 16  # number of discrete directions


def level_grid(level):
    """Cell-centre coordinates of a level; for level one also the (x, y, z) sorting indices."""
    if level == "one":
        X, Y, Z = np.loadtxt(MESH_CELL_CENTERS, usecols=(0, 1, 2), unpack=True)
        lone_mask = (X >= -0.3) & (X <= 0.3) & (Y >= -0.3) & (Y <= 0.3) & (Z >= 0) & (Z <= 1)
        grid_x, grid_y, grid_z = X[lone_mask], Y[lone_mask], Z[lone_mask]
        sorted_indices = np.lexsort((grid_z, grid_y, grid_x))
        return grid_x[sorted_indices], grid_y[sorted_indices], grid_z[sorted_indices], sorted_indices
    if level == "four":
        grid = np.mgrid[-1.45:1.45:30j, -1.45:1.45:30j, 0.05:2.95:30j]
    elif level == "three":
        grid = np.mgrid[-0.575:0.575:24j, -0.575:0.575:24j, 0.025:1.975:40j]
    elif level == "two":
        grid = np.mgrid[-0.4875:0.4875:40j, -0.4875:0.4875:40j, 0.0125:0.9875:40j]
    return grid[0].flatten(), grid[1].flatten(), grid[2].flatten(), None


def data_file(PATH, hrr, level, start, end, interp="linear"):
    suffix = "_nearest" if interp == "nearest" else ""
    return f"{PATH}McCaffrey{hrr}_{level}_{start}_{end}{suffix}.npz"


def level_points(level, hrr=None, PATH=None, starts=None, ends=None, interp="linear"):
    """Coordinate channels (gx, gy, gz, 3); nearest data use the stored 'coords'."""
    if interp == "nearest":
        coords = np.load(data_file(PATH, hrr, level, starts[0], ends[0], interp))["coords"]
        return coords.reshape(SHAPES[level] + (3,))
    grid_x, grid_y, grid_z, _ = level_grid(level)
    return np.vstack((grid_x, grid_y, grid_z)).T.reshape(SHAPES[level] + (3,))


def _split_rows(files, keys, test_ratio, ntrain):
    """Rows of train_test_split(test_size=test_ratio, random_state=42), reading only the needed ones."""
    sizes = [len(np.load(f)["Gs"]) for f in files]
    idx_train, idx_test = train_test_split(np.arange(sum(sizes)), test_size=test_ratio, random_state=42)
    wanted = np.concatenate((idx_train[:ntrain], idx_test))
    offsets = np.cumsum([0] + sizes)
    out = {k: [None] * len(wanted) for k in keys}
    for j, f in enumerate(files):
        data = np.load(f)
        sel = np.where((wanted >= offsets[j]) & (wanted < offsets[j + 1]))[0]
        if len(sel) == 0:
            continue
        for k in keys:
            for s_, r in zip(sel, data[k][wanted[sel] - offsets[j]]):
                out[k][s_] = r
        del data
    n = len(idx_train[:ntrain])
    return {k: (np.stack(v[:n]), np.stack(v[n:])) for k, v in out.items()}


def load_data(starts, ends, level, hrr, test_ratio=0.03, PATH="../../data/McCaffrey_single_hrr/McCaffrey58/", interp="linear", lowmem=False):
    """Per-level fixed-HRR dataset, split with train_test_split(test_size=0.03, random_state=42).
    Returns (Xs_train, Is_train, Xs_test, Is_test, Gs_train, Gs_test, scaler); I in units of scaler."""
    files = [data_file(PATH, hrr, level, starts[i], ends[i], interp) for i in range(len(starts))]
    X_trunk = np.load(files[0])["X_trunk"]
    if lowmem:
        parts = _split_rows(files, ["X_branch1", "X_branch2", "Is", "Gs"], test_ratio, ntrain=4)
        (X1_train, X1_test), (X2_train, X2_test), (Is_train, Is_test), (Gs_train, Gs_test) = \
            parts["X_branch1"], parts["X_branch2"], parts["Is"], parts["Gs"]
    else:
        kappas_list, Ts_list, Is_list, Gs_list = [], [], [], []
        for f in files:
            data = np.load(f)
            kappas_list.append(data["X_branch1"])
            Ts_list.append(data["X_branch2"])
            Is_list.append(data["Is"])
            Gs_list.append(data["Gs"])
            print(f"{f}: Is {data['Is'].shape}")
        X_branch1 = np.concatenate(kappas_list, axis=0)
        X_branch2 = np.concatenate(Ts_list, axis=0)
        Is = np.concatenate(Is_list, axis=0)
        Gs = np.concatenate(Gs_list, axis=0)
        X1_train, X1_test, X2_train, X2_test, Is_train, Is_test = train_test_split(X_branch1, X_branch2, Is, test_size=test_ratio, random_state=42)
        Gs_train, Gs_test = train_test_split(Gs, test_size=test_ratio, random_state=42)
    Gs_train, Gs_test = Gs_train.astype(np.float32, copy=False), Gs_test.astype(np.float32, copy=False)
    Xs_train = (X1_train.astype(np.float32, copy=False), X2_train.astype(np.float32, copy=False), X_trunk.astype(np.float32, copy=False))
    Xs_test = (X1_test.astype(np.float32, copy=False), X2_test.astype(np.float32, copy=False), X_trunk.astype(np.float32, copy=False))
    Is_train, Is_test = Is_train.astype(np.float32, copy=False), Is_test.astype(np.float32, copy=False)
    Xs_train, Is_train, Xs_test, Is_test, T_scaler, k_scaler, scaler = preprocess_data(len(X1_train), len(X1_test), Xs_train, Is_train, Xs_test, Is_test)

    if level == "one":
        _, _, _, idx = level_grid(level)
        Xs_train = (Xs_train[0][:, idx], Xs_train[1][:, idx], Xs_train[2])
        Xs_test = (Xs_test[0][:, idx], Xs_test[1][:, idx], Xs_test[2])
        Is_train = Is_train.reshape((len(Is_train), NS, -1))[:, :, idx].reshape((len(Is_train), -1))
        Is_test = Is_test.reshape((len(Is_test), NS, -1))[:, :, idx].reshape((len(Is_test), -1))
        Gs_train = Gs_train[:, idx]
        Gs_test = Gs_test[:, idx]
    print(f"Level {level}: {len(Is_train)} training and {len(Is_test)} test snapshots")
    return Xs_train, Is_train, Xs_test, Is_test, Gs_train, Gs_test, scaler


def load_previous_level_data(starts, ends, prev_level, hrr, test_ratio=0.03, PATH="../../data/McCaffrey_single_hrr/McCaffrey58/", interp="linear", lowmem=False):
    """Reference intensity of the coarser level (W/m^2/sr), same split as load_data."""
    files = [data_file(PATH, hrr, prev_level, starts[i], ends[i], interp) for i in range(len(starts))]
    if lowmem:
        Is_train, Is_test = _split_rows(files, ["Is"], test_ratio, ntrain=4)["Is"]
    else:
        Is = np.concatenate([np.load(f)["Is"] for f in files], axis=0)
        Is_train, Is_test = train_test_split(Is, test_size=test_ratio, random_state=42)
    return Is_train.astype(np.float32, copy=False), Is_test.astype(np.float32, copy=False)


def build_inputs(level, Xs, Is_prev, points, points_prev):
    """Branch and trunk inputs of one level.

    Level four: (x, y, z, kappa) and (x, y, z, T).
    Levels three to one: (x, y, z, I_1..I_16) on the coarser grid and (x, y, z, kappa, T).
    Trunk: the 16 directions.
    """
    N = len(Xs[0])
    gx, gy, gz = SHAPES[level]
    new_points = np.repeat(points[None, ...], N, axis=0).astype(np.float32)
    unique_ps, unique_ts = np.meshgrid(np.unique(Xs[-1][:, 0]), np.unique(Xs[-1][:, 1]))
    X_t = np.column_stack((unique_ps.flatten(), unique_ts.flatten()))
    if level == "four":
        X_b1 = np.concatenate((new_points, Xs[0].reshape((N, gx, gy, gz, 1))), axis=-1)
        X_b2 = np.concatenate((new_points, Xs[1].reshape((N, gx, gy, gz, 1))), axis=-1)
    else:
        px, py, pz = SHAPES[PREV[level]]
        Is_prev = np.transpose(Is_prev.reshape((len(Is_prev), NS, px, py, pz)), (0, 2, 3, 4, 1))
        new_points_prev = np.repeat(points_prev[None, ...], len(Is_prev), axis=0).astype(np.float32)
        X_b1 = np.concatenate((new_points_prev, Is_prev), axis=-1)
        X_b2 = np.concatenate((new_points, np.stack((Xs[0], Xs[1]), axis=2).reshape((N, gx, gy, gz, 2))), axis=-1)
    return X_b1, X_b2, X_t


def compute_G_from_I_uniform_weights(I, ns, npoints):
    """Incident radiation G = sum_k I_k * 4pi/ns."""
    N = I.shape[0]
    return np.sum(I.reshape(N, ns, npoints), axis=1) * (4 * np.pi) / ns


def outer_shell_mask(level):
    """Points of a level not covered by the next finer level."""
    x, y, z, _ = level_grid(level)
    if level == "four":
        inner = (x >= -0.6) & (x <= 0.6) & (y >= -0.6) & (y <= 0.6) & (z >= 0) & (z <= 2)
    elif level == "three":
        inner = (x >= -0.475) & (x <= 0.475) & (y >= -0.475) & (y <= 0.475) & (z >= 0) & (z <= 1)
    elif level == "two":
        inner = (x >= -0.3) & (x <= 0.3) & (y >= -0.3) & (y <= 0.3) & (z >= 0) & (z <= 1)
    else:
        inner = np.zeros_like(x, dtype=bool)
    return ~inner


# Cell sizes of the global errors; level two uses 0.02 as in the paper (true spacing 0.025).
DX = {"four": 0.1, "three": 0.05, "two": 0.02, "one": 0.0125}


def nested_errors(I_true, I_pred, G_true, G_pred):
    """Per-level (outer shell) and volume-weighted global errors of the stitched prediction.
    I_*, G_*: dict level -> (N, 16*n), (N, n)."""
    I_errors, G_errors = [], []
    num_I, den_I, num_G, den_G = 0.0, 0.0, 0.0, 0.0
    for level in LEVELS:
        shell = outer_shell_mask(level)
        N, npts = len(G_pred[level]), shell.size
        It = I_true[level][:N].reshape(N, NS, npts)[:, :, shell].reshape(N, -1)
        Ip = I_pred[level].reshape(N, NS, npts)[:, :, shell].reshape(N, -1)
        Gt, Gp = G_true[level][:N, shell], G_pred[level][:, shell]
        I_errors.append(np.mean(np.linalg.norm(It - Ip, axis=1) / np.linalg.norm(It, axis=1)))
        G_errors.append(np.linalg.norm(Gt - Gp) / np.linalg.norm(Gt))
        dV = DX[level]**3
        num_I = num_I + np.sum((It - Ip).reshape(N, NS, -1)**2, axis=2) * dV
        den_I = den_I + np.sum(It.reshape(N, NS, -1)**2, axis=2) * dV
        num_G = num_G + np.sum((Gt - Gp)**2, axis=1) * dV
        den_G = den_G + np.sum(Gt**2, axis=1) * dV
    eps_I_global = np.mean(np.sqrt(num_I / den_I))
    eps_G_global = np.mean(np.sqrt(num_G / den_G))
    return I_errors, G_errors, eps_I_global, eps_G_global


# 3D SSIM, adapted from https://github.com/Po-Hsun-Su/pytorch-ssim
def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()

def create_window_3D(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t())
    _3D_window = _1D_window.mm(_2D_window.reshape(1, -1)).reshape(window_size, window_size, window_size).float().unsqueeze(0).unsqueeze(0)
    window = _3D_window.expand(channel, 1, window_size, window_size, window_size).contiguous()
    return window

def _ssim_3D(img1, img2, window, window_size, channel, size_average = True):
    mu1 = F.conv3d(img1, window, padding = window_size//2, groups = channel)
    mu2 = F.conv3d(img2, window, padding = window_size//2, groups = channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)

    mu1_mu2 = mu1*mu2

    sigma1_sq = F.conv3d(img1*img1, window, padding = window_size//2, groups = channel) - mu1_sq
    sigma2_sq = F.conv3d(img2*img2, window, padding = window_size//2, groups = channel) - mu2_sq
    sigma12 = F.conv3d(img1*img2, window, padding = window_size//2, groups = channel) - mu1_mu2

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def ssim3D(img1, img2, window_size = 11, size_average = True):
    (_, channel, _, _, _) = img1.size()
    window = create_window_3D(window_size, channel)
    
    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)
    
    return _ssim_3D(img1, img2, window, window_size, channel, size_average)


def count_model_params(model):
    """Trainable parameters (n_deepxde, n_real); n_deepxde counts a complex entry once, as in the paper."""
    params = [p for p in model.parameters() if p.requires_grad]
    return sum(p.numel() for p in params), sum(p.numel() * 2 if p.is_complex() else p.numel() for p in params)


class Logger(object):
    """Write stdout to both the terminal and a log file."""
    def __init__(self, filename="Default.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        sys.stdout = self.terminal
        self.log.close()
