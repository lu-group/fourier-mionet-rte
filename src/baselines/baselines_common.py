"""Shared code of the Appendix G baselines: data, the level-four Fourier-MIONet and nested metrics."""
import gc
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import deepxde as dde
from sklearn.model_selection import train_test_split

sys.path.append("../3d_McCaffrey_single_hrr")  # shared 3D model and data utilities
from utils import preprocess_data, ssim3D, count_model_params, Logger
from fourier_mionet3d import QuadrupleCartesianProd, MIONetCartesianProd, decoder, branch_withx

DATA_PATH = "../../data/McCaffrey_single_hrr/McCaffrey58/"
MESH_TXT = "../../data/meshCellCenters.txt"
NS = 16                          # discrete ordinates
STARTS = np.arange(20, 60, 5)    # 8 windows of 5 s, t = 20-60 s
ENDS = np.arange(25, 65, 5)

LEVELS = ("four", "three", "two", "one")
GRID = {"four": (30, 30, 30), "three": (24, 24, 40),
        "two": (40, 40, 40), "one": (48, 48, 80)}
PREV = {"four": None, "three": "four", "two": "three", "one": "two"}
MGRID = {
    "four":  np.mgrid[-1.45:1.45:30j, -1.45:1.45:30j, 0.05:2.95:30j],
    "three": np.mgrid[-0.575:0.575:24j, -0.575:0.575:24j, 0.025:1.975:40j],
    "two":   np.mgrid[-0.4875:0.4875:40j, -0.4875:0.4875:40j, 0.0125:0.9875:40j],
}
# Per-level batch size (Medium)
BATCH_B = {"four": 16, "three": 16, "two": 16, "one": 8}
# width -> (modes1, modes2, modes3, nblocks)
MODE_MAP = {16: (4, 4, 4, 1), 24: (8, 8, 4, 2), 32: (8, 8, 8, 2), 48: (12, 12, 8, 3)}


# ============================== data ==============================
def _pick(data, *names):
    for n in names:
        if n in data:
            return data[n]
    raise KeyError(f"none of {names} in {sorted(data.keys())}")


def compute_G_from_I_uniform_weights(I, ns, npoints):
    N = I.shape[0]
    I_reshaped = I.reshape(N, ns, npoints)
    weight_k = (4 * np.pi) / ns
    G = np.sum(I_reshaped, axis=1) * weight_k
    return G


def load_previous_level_data(starts, ends, prev_level, hrr, test_ratio=0.03, PATH=DATA_PATH):
    Is_list = []
    for start, end in zip(starts, ends):
        data = np.load(f"{PATH}McCaffrey{hrr}_{prev_level}_{start}_{end}.npz")
        Is_list.append(_pick(data, "Is", "I"))
    Is = np.concatenate(Is_list, axis=0)
    Is_train, Is_test = train_test_split(Is, test_size=test_ratio, random_state=42)
    return Is_train.astype(np.float32, copy=False), Is_test.astype(np.float32, copy=False)


def load_data(starts, ends, level, hrr, test_ratio=0.03, PATH=DATA_PATH, n_show=20):
    kappas_list, Ts_list, Is_list, Gs_list = [], [], [], []
    for start, end in zip(starts, ends):
        data = np.load(f"{PATH}McCaffrey{hrr}_{level}_{start}_{end}.npz")
        kappas_list.append(data["X_branch1"])
        Ts_list.append(data["X_branch2"])
        Is_list.append(_pick(data, "Is", "I"))
        Gs_list.append(_pick(data, "Gs", "G"))
        X_trunk = data["X_trunk"]
    X_branch1 = np.concatenate(kappas_list, axis=0)
    X_branch2 = np.concatenate(Ts_list, axis=0)
    Is = np.concatenate(Is_list, axis=0)
    Gs = np.concatenate(Gs_list, axis=0)
    print(f"kappas_all: {X_branch1.shape}, Ts_all: {X_branch2.shape}, Gs: {Gs.shape}, Is: {Is.shape}")

    X1_train, X1_test, X2_train, X2_test, Is_train, Is_test = train_test_split(X_branch1, X_branch2, Is, test_size=test_ratio, random_state=42)
    Gs_train, Gs_test = train_test_split(Gs, test_size=test_ratio, random_state=42)
    Gs_train, Gs_test = Gs_train.astype(np.float32, copy=False), Gs_test.astype(np.float32, copy=False)
    f32 = lambda a: a.astype(np.float32, copy=False)
    Xs_train, Is_train = (f32(X1_train), f32(X2_train), f32(X_trunk)), f32(Is_train)
    Xs_test0, Is_test0 = (f32(X1_test), f32(X2_test), f32(X_trunk)), f32(Is_test)

    Xs_train, Is_train, Xs_test0, Is_test0, T_scaler, k_scaler, scaler = preprocess_data(
        len(X1_train), len(X1_test), Xs_train, Is_train, Xs_test0, Is_test0, isPCA=False, n_pca=0)
    Xs_test, Is_test = (Xs_test0[0][:n_show], Xs_test0[1][:n_show], Xs_test0[-1]), Is_test0[:n_show]
    return Xs_train, Is_train, Xs_test, Is_test, Xs_test0, Is_test0, Gs_train, Gs_test, scaler


def mesh_one_order(mesh_txt=MESH_TXT):
    """Level-one sorting indices and ordered cell coordinates."""
    X, Y, Z = np.loadtxt(mesh_txt, usecols=(0, 1, 2), unpack=True)
    lone_mask = (X >= -0.3) & (X <= 0.3) & (Y >= -0.3) & (Y <= 0.3) & (Z >= 0) & (Z <= 1)
    grid_x, grid_y, grid_z = X[lone_mask], Y[lone_mask], Z[lone_mask]
    sorted_indices = np.lexsort((grid_z, grid_y, grid_x))
    return sorted_indices, grid_x[sorted_indices], grid_y[sorted_indices], grid_z[sorted_indices]


def level_grid(level):
    """(grid_x, grid_y, grid_z) of a level."""
    if level == "one":
        _, gx, gy, gz = mesh_one_order()
        return gx, gy, gz
    return MGRID[level]


def level_coords(level):
    """Physical coordinates of a level as (gx, gy, gz, 3) float32."""
    grid_x, grid_y, grid_z = level_grid(level)
    coords = np.stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()], axis=1)
    return coords.astype(np.float32).reshape(*GRID[level], 3)


def reorder_one(Xs, Is, Gs=None):
    """Apply the level-one lexsort ordering to (kappa, T), I and G."""
    sorted_indices, _, _, _ = mesh_one_order()
    Xs = (Xs[0][:, sorted_indices], Xs[1][:, sorted_indices], Xs[2])
    Is = Is.reshape((len(Is), NS, -1))[:, :, sorted_indices].reshape((len(Is), -1))
    if Gs is not None:
        Gs = Gs[:, sorted_indices]
    return Xs, Is, Gs


def build_resampler(src_level, tgt_level):
    """Trilinear resampler between two level grids."""
    src = level_coords(src_level)
    tgt = level_coords(tgt_level)
    lo = src.reshape(-1, 3).min(0)
    hi = src.reshape(-1, 3).max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    norm = 2.0 * (tgt - lo) / span - 1.0
    # grid_sample's last dim is ordered (W, H, D); our tensors are (D=gx, H=gy, W=gz)
    grid_np = np.stack([norm[..., 2], norm[..., 1], norm[..., 0]], axis=-1)[None].astype(np.float32)

    def resample(field):
        g = torch.as_tensor(grid_np, device=field.device).expand(field.shape[0], *grid_np.shape[1:])
        return F.grid_sample(field, g, mode="bilinear", align_corners=True, padding_mode="border")

    return resample


def resample_flat(Is_flat, src_level, tgt_level, batch=8):
    """Resample a flat (N, 16*n) field onto tgt_level."""
    resample = build_resampler(src_level, tgt_level)
    sgx, sgy, sgz = GRID[src_level]
    out = []
    for i in range(0, len(Is_flat), batch):
        chunk = torch.from_numpy(np.ascontiguousarray(Is_flat[i:i + batch]).reshape(-1, NS, sgx, sgy, sgz))
        out.append(resample(chunk).reshape(len(chunk), -1).numpy())
    return np.concatenate(out, axis=0)


# ======================= level-four Fourier-MIONet =======================


def deeponet_3d_fourier(X_train, I_train, X_test, I_test, level="four", hrr="58",
                        isRestore=False,
                        model_restore_path="",
                        model_save_path="",
                        output_dir="./logs/history",
                        activation="swish",
                        batch_b=16,
                        n=32,
                        modes1=8, modes2=8, modes3=8, nblocks=2,
                        iterations=300000,
                        optimizer="adam"):
    """Level-four Fourier-MIONet (no coarse input) on any grid."""
    dim_x = X_train[-1].shape[-1]
    activation = {"gelu": torch.nn.GELU(), "swish": torch.nn.SiLU()}.get(activation, activation)

    data = QuadrupleCartesianProd(X_train, I_train, X_test, I_test)
    net = MIONetCartesianProd(
        [None, branch_withx(n)],
        [None, branch_withx(n)],
        [dim_x, n, n, n],
        activation,
        "Glorot normal",
        merge_operation="sum",
        layer_sizes_output_merger=[n, decoder(modes1, modes2, modes3, n, nblocks)],
    )
    net.apply_output_transform(lambda inputs, outputs: outputs ** 2)
    print("# Parameters (deepxde, real):", count_model_params(net))

    model = dde.Model(data, net)
    if optimizer == "adam":
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    model.compile(optimizer, decay=("inverse time", max(1, iterations // 1000), 1e-1), metrics=["l2 relative error"])
    if isRestore:
        model.restore(model_restore_path, device=None if torch.cuda.is_available() else "cpu")
        print("Model restored from: ", model_restore_path)
    else:
        print("Batch size of branch:", batch_b, ", #Iterations:", iterations)
        checkpointer = dde.callbacks.ModelCheckpoint(model_save_path, save_better_only=True, period=2000)
        losshistory, train_state = model.train(iterations=iterations, batch_size=batch_b, display_every=500,
                                               callbacks=[checkpointer], model_save_path=model_save_path)
        dde.utils.save_loss_history(losshistory, f"{output_dir}/{model_save_path.split('/')[-1]}_loss.dat")
    return model


def build_inputs(level, Xs, grid, X_trunk_unique):
    """Branch inputs (x, y, z, kappa) and (x, y, z, T) on the level's grid; trunk = angles."""
    gx, gy, gz = GRID[level]
    grid_x, grid_y, grid_z = grid
    n = len(Xs[0])
    unique_ps, unique_ts = X_trunk_unique
    trunk = np.column_stack((unique_ps.flatten(), unique_ts.flatten()))
    new_points = np.vstack((grid_x.flatten(), grid_y.flatten(), grid_z.flatten())).T.reshape(gx, gy, gz, 3)
    new_points_n = np.repeat(new_points[None, ...], n, axis=0).astype(np.float32)
    shape = (n, gx, gy, gz, 1)
    return (np.concatenate((new_points_n, Xs[0].reshape(shape)), axis=-1),
            np.concatenate((new_points_n, Xs[1].reshape(shape)), axis=-1),
            trunk)


# ======================= train / restore one level =======================
def train_level(level, hrr, width, iterations, batch_b, modes1, modes2, modes3, nblocks, data_path,
                MODEL_PATH="./model", LOG_PATH="./logs"):
    """Train the Fourier-MIONet without coarse conditioning on one level's grid."""
    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(f"{LOG_PATH}/history", exist_ok=True)
    logger = Logger(f"{LOG_PATH}/log{hrr}_none_{level}_{width}_{modes1}_{modes2}_{modes3}_{nblocks}_{iterations}.log")
    sys.stdout = logger

    starts, ends = STARTS, ENDS
    Xs_train, Is_train, Xs_test, Is_test, Xs_test0, Is_test0, Gs_train, Gs_test, scaler = \
        load_data(starts, ends, level, hrr, test_ratio=0.03, PATH=data_path, n_show=10)
    if level == "one":
        Xs_train, Is_train, Gs_train = reorder_one(Xs_train, Is_train, Gs_train)
        Xs_test, Is_test, _ = reorder_one(Xs_test, Is_test, None)
        Xs_test0, Is_test0, Gs_test = reorder_one(Xs_test0, Is_test0, Gs_test)

    grid = level_grid(level)
    trunk_unique = np.meshgrid(np.unique(Xs_train[-1][:, 0]), np.unique(Xs_train[-1][:, 1]))
    X_train = build_inputs(level, Xs_train, grid, trunk_unique)
    X_test = build_inputs(level, Xs_test, grid, trunk_unique)
    X_test0 = build_inputs(level, Xs_test0, grid, trunk_unique)

    tag = f"{hrr}_none_{level}_{width}_{modes1}_{modes3}_{nblocks}"
    model = deeponet_3d_fourier(
        X_train, Is_train, X_test, Is_test, level, hrr,
        isRestore=False,
        model_save_path=f"{MODEL_PATH}/model{tag}",
        output_dir=f"{LOG_PATH}/history",
        batch_b=batch_b, n=width,
        modes1=modes1, modes2=modes2, modes3=modes3, nblocks=nblocks,
        iterations=iterations)

    test_errors = []
    with torch.no_grad():
        for i in range(len(Is_test0)):
            predictions = model.predict((X_test0[0][i:i + 1], X_test0[1][i:i + 1], X_test0[-1]))
            test_errors.append(dde.metrics.mean_l2_relative_error(scaler * Is_test0[i:i + 1], scaler * predictions))
    print("Mean l2 relative error of testing dataset", np.mean(test_errors))
    logger.close()



def load_model(hrr, starts, ends, width, level, iterations, PATH, MODEL_PATH="./model"):
    """Restore one level's model, predict the test frames and score them."""
    Xs_train, Is_train, Xs_test, Is_test, Xs_test0, Is_test0, Gs_train, Gs_test, scaler = \
        load_data(starts, ends, level, hrr, test_ratio=0.03, PATH=PATH, n_show=20)
    if level == "one":
        Xs_train, Is_train, Gs_train = reorder_one(Xs_train, Is_train, Gs_train)
        Xs_test, Is_test, _ = reorder_one(Xs_test, Is_test, None)
        Xs_test0, Is_test0, Gs_test = reorder_one(Xs_test0, Is_test0, Gs_test)

    grid = level_grid(level)
    gx, gy, gz = GRID[level]
    trunk_unique = np.meshgrid(np.unique(Xs_train[-1][:, 0]), np.unique(Xs_train[-1][:, 1]))
    X_train = build_inputs(level, Xs_train, grid, trunk_unique)
    X_test = build_inputs(level, Xs_test, grid, trunk_unique)
    X_test0 = build_inputs(level, Xs_test0, grid, trunk_unique)

    modes1, modes2, modes3, nblocks = MODE_MAP[width]
    tag = f"{hrr}_none_{level}_{width}_{modes1}_{modes3}_{nblocks}"
    model = deeponet_3d_fourier(
        X_train, Is_train, X_test, Is_test, level, hrr,
        isRestore=True,
        model_restore_path=f"{MODEL_PATH}/model{tag}-{iterations}.pt",
        n=width, modes1=modes1, modes2=modes2, modes3=modes3, nblocks=nblocks,
        iterations=iterations)

    pred_test = []
    t0 = time.time()
    for i in range(len(Is_test0)):
        pred_test.append(model.predict((X_test0[0][i:i + 1], X_test0[1][i:i + 1], X_test0[-1])))
    dt = (time.time() - t0) / max(len(Is_test0), 1)
    pred_all = np.concatenate(pred_test, axis=0)
    print(f"Inference time per frame ({level}): {dt:.4f}s")

    print(f"=============== level {level} ===============")
    Gs_pred, _ = evaluate_level(pred_all, Is_test0, Gs_test, gx, gy, gz, scaler, level, hrr)

    # free the training-side arrays before the next level is loaded
    del model, X_train, X_test, X_test0, Is_train, Is_test, Xs_train, Xs_test, Xs_test0, Gs_train
    gc.collect()
    return pred_all, dt, Is_test0, grid, scaler, Gs_pred, Gs_test



# ============================== metrics ==============================
def evaluate_level(pred_all, Is_test0, Gs_test, gx, gy, gz, scaler, level="", hrr=""):
    """Per-level relative L2 error and 3D SSIM of I and G. Returns (Gs_pred, per-frame errors)."""
    nx = gx * gy * gz
    N = len(pred_all)
    test_errors = [dde.metrics.mean_l2_relative_error(scaler * Is_test0[i:i + 1], scaler * pred_all[i:i + 1])
                   for i in range(N)]
    print("Mean l2 relative error of testing dataset ", level, hrr, ":", np.mean(test_errors))

    ssims = []
    with torch.no_grad():
        for s in range(NS):
            for i in range(N):
                img1 = torch.from_numpy(scaler * Is_test0[i:i + 1, s * nx:(s + 1) * nx].reshape((1, 1, gx, gy, gz)))
                img2 = torch.from_numpy(scaler * pred_all[i:i + 1, s * nx:(s + 1) * nx].reshape((1, 1, gx, gy, gz)))
                lo, hi = img1.min(), img1.max()  # min-max normalized by the reference
                ssims.append(ssim3D((img1 - lo) / (hi - lo), (img2 - lo) / (hi - lo)).numpy())
    print("Mean 3D SSIM of testing dataset", np.mean(ssims))

    Gs_pred = compute_G_from_I_uniform_weights(scaler * pred_all, NS, nx)
    print("L2 relative error of testing Gs", level, hrr, ":", dde.metrics.l2_relative_error(Gs_test[:N], Gs_pred))
    G_ssims = []
    for i in range(N):
        img1 = torch.from_numpy(Gs_test[i].reshape((1, 1, gx, gy, gz)))
        img2 = torch.from_numpy(Gs_pred[i].reshape((1, 1, gx, gy, gz)))
        min_val, max_val = img1.min(), img1.max()
        G_ssims.append(ssim3D((img1 - min_val) / (max_val - min_val), (img2 - min_val) / (max_val - min_val)).numpy())
    print("Mean 3D SSIM of testing Gs", np.mean(G_ssims))
    return Gs_pred, test_errors


def evaluate_nested(Is_preds, Is_tests, Gs_preds, Gs_tests, grids, scaler, dts=None):
    """Score per-level predictions (four ... one) on the stitched nested grid."""
    Is_pred4, Is_pred3, Is_pred2, Is_pred1 = Is_preds
    Is_test4, Is_test3, Is_test2, Is_test1 = Is_tests
    Gs_pred4, Gs_pred3, Gs_pred2, Gs_pred1 = Gs_preds
    Gs_test4, Gs_test3, Gs_test2, Gs_test1 = Gs_tests
    (X4, Y4, Z4), (X3, Y3, Z3), (X2, Y2, Z2), (X1, Y1, Z1) = grids
    if dts is not None:
        print("Time taken for each model: ", *dts, "Total time:", sum(dts), "seconds")

    X1, Y1, Z1 = np.tile(X1.flatten(), 16), np.tile(Y1.flatten(), 16), np.tile(Z1.flatten(), 16)
    X2, Y2, Z2 = np.tile(X2.flatten(), 16), np.tile(Y2.flatten(), 16), np.tile(Z2.flatten(), 16)
    X3, Y3, Z3 = np.tile(X3.flatten(), 16), np.tile(Y3.flatten(), 16), np.tile(Z3.flatten(), 16)
    X4, Y4, Z4 = np.tile(X4.flatten(), 16), np.tile(Y4.flatten(), 16), np.tile(Z4.flatten(), 16)

    lthree_mask = (X4 >= -0.6) & (X4 <= 0.6) & (Y4 >= -0.6) & (Y4 <= 0.6) & (Z4 >= 0) & (Z4 <= 2)
    ltwo_mask = (X3 >= -0.475) & (X3 <= 0.475) & (Y3 >= -0.475) & (Y3 <= 0.475) & (Z3 >= 0) & (Z3 <= 1)
    lone_mask = (X2 >= -0.3) & (X2 <= 0.3) & (Y2 >= -0.3) & (Y2 <= 0.3) & (Z2 >= 0) & (Z2 <= 1)
    Is_pred4f, Is_pred3f, Is_pred2f, Is_pred1f = Is_pred4[:, ~lthree_mask], Is_pred3[:, ~ltwo_mask], Is_pred2[:, ~lone_mask], Is_pred1
    Is_test4f, Is_test3f, Is_test2f, Is_test1f = Is_test4[:, ~lthree_mask], Is_test3[:, ~ltwo_mask], Is_test2[:, ~lone_mask], Is_test1

    I_errors = [dde.metrics.mean_l2_relative_error(scaler * t, scaler * p) for t, p in
                ((Is_test4f, Is_pred4f), (Is_test3f, Is_pred3f), (Is_test2f, Is_pred2f), (Is_test1f, Is_pred1f))]

    nx4_sp, nx3_sp, nx2_sp = lthree_mask.shape[0] // 16, ltwo_mask.shape[0] // 16, lone_mask.shape[0] // 16
    Gs_pred4f, Gs_pred3f, Gs_pred2f, Gs_pred1f = Gs_pred4[:, ~lthree_mask[:nx4_sp]], Gs_pred3[:, ~ltwo_mask[:nx3_sp]], Gs_pred2[:, ~lone_mask[:nx2_sp]], Gs_pred1
    Gs_test4f = Gs_test4[:len(Gs_pred4f), ~lthree_mask[:nx4_sp]]
    Gs_test3f = Gs_test3[:len(Gs_pred3f), ~ltwo_mask[:nx3_sp]]
    Gs_test2f = Gs_test2[:len(Gs_pred2f), ~lone_mask[:nx2_sp]]
    Gs_test1f = Gs_test1[:len(Gs_pred1f)]
    G_errors = [dde.metrics.l2_relative_error(t, p) for t, p in
                ((Gs_test4f, Gs_pred4f), (Gs_test3f, Gs_pred3f), (Gs_test2f, Gs_pred2f), (Gs_test1f, Gs_pred1f))]

    # Volume-weighted global errors
    nx4, nx3, nx2, nx1 = X4[~lthree_mask].shape[0] // 16, X3[~ltwo_mask].shape[0] // 16, X2[~lone_mask].shape[0] // 16, X1.shape[0] // 16
    h = np.hstack((np.full(nx4, 0.1), np.full(nx3, 0.05), np.full(nx2, 0.02), np.full(nx1, 0.0125)))
    dV = h ** 3
    l2_norm_errs = []
    for s in range(16):
        abs_errs = np.hstack((abs(Is_pred4f[:, s * nx4:(s + 1) * nx4] - Is_test4f[:, s * nx4:(s + 1) * nx4]),
                              abs(Is_pred3f[:, s * nx3:(s + 1) * nx3] - Is_test3f[:, s * nx3:(s + 1) * nx3]),
                              abs(Is_pred2f[:, s * nx2:(s + 1) * nx2] - Is_test2f[:, s * nx2:(s + 1) * nx2]),
                              abs(Is_pred1f[:, s * nx1:(s + 1) * nx1] - Is_test1f[:, s * nx1:(s + 1) * nx1])))
        truths = np.hstack((Is_test4f[:, s * nx4:(s + 1) * nx4], Is_test3f[:, s * nx3:(s + 1) * nx3],
                            Is_test2f[:, s * nx2:(s + 1) * nx2], Is_test1f[:, s * nx1:(s + 1) * nx1]))
        l2_norm_errs.append(np.sqrt(np.sum(dV * abs_errs ** 2, axis=1) / np.sum(dV * truths ** 2, axis=1)))
    l2_norm_err = np.mean(np.concatenate(l2_norm_errs))

    abs_errs = np.hstack((abs(Gs_pred4f - Gs_test4f), abs(Gs_pred3f - Gs_test3f), abs(Gs_pred2f - Gs_test2f), abs(Gs_pred1f - Gs_test1f)))
    truths = np.hstack((Gs_test4f, Gs_test3f, Gs_test2f, Gs_test1f))
    l2_norm_err_G = np.mean(np.sqrt(np.sum(dV * abs_errs ** 2, axis=1) / np.sum(dV * truths ** 2, axis=1)))

    print("I errors by level:", I_errors)
    print("G errors by level:", G_errors)
    print("==================== Results Summary =========================")
    print("L2 Norm Error for I:", l2_norm_err)
    print("L2 Norm Error for G:", l2_norm_err_G)
    return {"I_errors": I_errors, "G_errors": G_errors, "l2_I": l2_norm_err, "l2_G": l2_norm_err_G}
