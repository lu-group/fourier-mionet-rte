"""Evaluate the variable-HRR models on the six held-out windows (Table F.11).

individual: each level takes the reference coarser solution.
nested:     each level takes the predicted coarser solution.
    python McCaffreyAll_heldout_eval.py --windows 30 60 125 170 205 225
"""
import argparse
import gc
import json
import os
import time

import numpy as np
import torch

import sys
sys.path.append("../3d_McCaffrey_single_hrr")  # shared model and data utilities
import McCaffreyAll_model_loader as ml
from utils import level_grid, outer_shell_mask, DX, LEVELS, PREV, SHAPES, NS, ssim3D
from fourier_mionet3d import CONFIGS
from energy_conservation import energy_terms

WINDOWS = list(zip(ml.STARTS_TEST, ml.ENDS_TEST))
# Checkpoint iteration of each level in the paper, keyed by width
CKPTS = {
    16: {"four": 300000, "three": 300000, "two": 734, "one": 2200},
    24: {"four": 300000, "three": 367, "two": 1100, "one": 4400},
    32: {"four": 30000, "three": 2200, "two": 4400, "one": 35000},
    48: {"four": 18000, "three": 2200, "two": 67000, "one": 60000},
}
NAMES = {16: "Tiny", 24: "Small", 32: "Medium", 48: "Large"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(width, level):
    modes1, modes2, modes3, nblocks = CONFIGS[width]
    it = CKPTS[width][level]
    starts, ends = [245] + ml.STARTS_TEST, [250] + ml.ENDS_TEST
    path = f"{ml.MODEL_PATH}/model_all_fourier_{level}_{width}_{it}-{it}.pt"
    model = ml.deeponet_3d_fourier_loader(
        [(ml.PATH, np.array(starts), np.array(ends))], [PREV[level], level],
        isRestore=True, model_restore_path=path, n=width,
        modes1=modes1, modes2=modes2, modes3=modes3, nblocks=nblocks)
    model.net.eval()
    return model, path


def predict(model, X_b1, X_b2, X_t):
    out = []
    with torch.no_grad():
        for i in range(len(X_b1)):
            out.append(model.predict((X_b1[i:i + 1], X_b2[i:i + 1], X_t)))
    return np.concatenate(out).astype(np.float32)  # model units, (N, 16*nx), direction-major


def rel_l2_rows(true, pred):
    return np.linalg.norm(true - pred, axis=1) / np.linalg.norm(true, axis=1)


def G_from_I(I, nx):
    return I.reshape(len(I), NS, nx).sum(axis=1) * (4 * np.pi / NS)


def ssim_I(true, pred, shape):
    """Per-snapshot 3D SSIM averaged over the 16 directions."""
    gx, gy, gz = shape
    res = np.empty(len(true))
    for i in range(len(true)):
        a = torch.from_numpy(true[i].reshape(NS, 1, gx, gy, gz)).to(DEVICE)
        b = torch.from_numpy(pred[i].reshape(NS, 1, gx, gy, gz)).to(DEVICE)
        mn = a.amin(dim=(1, 2, 3, 4), keepdim=True)
        mx = a.amax(dim=(1, 2, 3, 4), keepdim=True)
        res[i] = ssim3D((a - mn) / (mx - mn), (b - mn) / (mx - mn)).item()
    return res


def ssim_G(true, pred, shape):
    gx, gy, gz = shape
    a = torch.from_numpy(true.reshape(-1, 1, gx, gy, gz).astype(np.float32))
    b = torch.from_numpy(pred.reshape(-1, 1, gx, gy, gz).astype(np.float32))
    res = np.empty(len(true))
    for i in range(len(true)):
        ai, bi = a[i:i + 1].to(DEVICE), b[i:i + 1].to(DEVICE)
        mn, mx = ai.min(), ai.max()
        res[i] = ssim3D((ai - mn) / (mx - mn), (bi - mn) / (mx - mn)).item()
    return res


def load_level(win, level):
    s, e = win
    X, Is, Gs = ml.load_test_dataset([(ml.PATH, np.array([s]), np.array([e]))], [PREV[level], level], test_indices={0})
    return X, Is.cpu().numpy(), Gs.astype(np.float32)


def evaluate_window(win, widths, modes, out_dir, do_ssim):
    t0 = time.time()
    per = {w: {m: {} for m in modes} for w in widths}     # per-snapshot arrays
    prev_pred = {w: {m: None for m in modes} for w in widths}
    gnum = {w: {m: 0.0 for m in modes} for w in widths}   # global composite accumulators
    gden = {w: {m: 0.0 for m in modes} for w in widths}
    Gnum = {w: {m: 0.0 for m in modes} for w in widths}
    Gden = {w: {m: 0.0 for m in modes} for w in widths}
    for level in LEVELS:
        (X_b1, X_b2, X_t), Is_true, Gs_true = load_level(win, level)
        X_b1, X_b2, X_t = X_b1.cpu().numpy(), X_b2.cpu().numpy(), X_t.cpu().numpy()
        N = len(Is_true)
        shape = SHAPES[level]
        nx = int(np.prod(shape))
        I_true = Is_true * ml.SCALER
        mask = outer_shell_mask(level)
        dV = DX[level] ** 3
        truthsq = (I_true.reshape(N, NS, nx)[:, :, mask] ** 2).sum(-1) * dV      # (N,16)
        Gtruthsq = (Gs_true[:, mask] ** 2).sum(-1) * dV
        for w in widths:
            model, path = build_model(w, level)
            for m in modes:
                if m == "nested" and level != "four":
                    xb1 = X_b1.copy()
                    xb1[..., 3:] = prev_pred[w][m]
                else:
                    xb1 = X_b1
                pred = predict(model, xb1, X_b2, X_t)
                I_pred = pred * ml.SCALER
                G_pred = G_from_I(I_pred, nx)
                r = per[w][m]
                r[f"eI_{level}"] = rel_l2_rows(I_true, I_pred)
                r[f"eG_{level}"] = rel_l2_rows(Gs_true, G_pred)
                r[f"Gsq_err_{level}"] = ((Gs_true - G_pred) ** 2).sum(-1)
                r[f"Gsq_true_{level}"] = (Gs_true ** 2).sum(-1)
                if do_ssim and m == "individual":
                    r[f"ssimI_{level}"] = ssim_I(I_true, I_pred, shape)
                    r[f"ssimG_{level}"] = ssim_G(Gs_true, G_pred, shape)
                d = (I_pred - I_true).reshape(N, NS, nx)[:, :, mask]
                gnum[w][m] = gnum[w][m] + (d ** 2).sum(-1) * dV
                gden[w][m] = gden[w][m] + truthsq
                Gnum[w][m] = Gnum[w][m] + ((G_pred - Gs_true)[:, mask] ** 2).sum(-1) * dV
                Gden[w][m] = Gden[w][m] + Gtruthsq
                if level == "one":
                    T4 = X_b2[..., -1].reshape(N, nx) * ml.T_SCALER
                    kappa = X_b2[..., -2].reshape(N, nx)
                    gx, gy, gz, _ = level_grid("one")
                    r.update(energy_terms(I_pred, I_true, G_pred, Gs_true, T4, kappa, gx, gy, gz))
                elif m == "nested":
                    prev_pred[w][m] = np.ascontiguousarray(np.transpose(pred.reshape((N, NS) + shape), (0, 2, 3, 4, 1)))
                print(f"[{win}] {NAMES[w]:6s} {m:10s} level {level}: eps_I {100 * r[f'eI_{level}'].mean():.3f}%"
                      f"  eps_G {100 * r[f'eG_{level}'].mean():.3f}%", flush=True)
                del pred, I_pred, G_pred, d
            model.data.close()
            del model
            torch.cuda.empty_cache()
        del X_b1, X_b2, Is_true, I_true, Gs_true
        gc.collect()
    for w in widths:
        for m in modes:
            per[w][m]["eI_global_dir"] = np.sqrt(gnum[w][m] / gden[w][m])   # (N,16)
            per[w][m]["eG_global"] = np.sqrt(Gnum[w][m] / Gden[w][m])
            np.savez(f"{out_dir}/perframe_{win[0]}_{win[1]}_{NAMES[w]}_{m}.npz", **per[w][m])
    print(f"[{win}] done in {time.time() - t0:.0f}s", flush=True)
    return per


def summarize(frames):
    """frames: list of per-snapshot dicts (one per window) -> table row."""
    cat = {k: np.concatenate([f[k] for f in frames]) for k in frames[0]}
    row = {"frames": int(len(cat["eI_four"]))}
    for lv in LEVELS:
        row[f"eI_{lv}"] = float(cat[f"eI_{lv}"].mean())
        row[f"eG_{lv}"] = float(cat[f"eG_{lv}"].mean())
        row[f"eG_frob_{lv}"] = float(np.sqrt(cat[f"Gsq_err_{lv}"].sum() / cat[f"Gsq_true_{lv}"].sum()))
        if f"ssimI_{lv}" in cat:
            row[f"ssimI_{lv}"] = float(cat[f"ssimI_{lv}"].mean())
            row[f"ssimG_{lv}"] = float(cat[f"ssimG_{lv}"].mean())
    row["eI_global"] = float(cat["eI_global_dir"].mean())
    row["eG_global"] = float(cat["eG_global"].mean())
    src_p = cat["qems"] - cat["qabs_pred"]
    src_t = cat["qems"] - cat["qabs_true"]
    row["eps_Qout"] = float(abs(src_p.mean() - src_t.mean()) / abs(src_t.mean()))  # = eps_chiR at a fixed Q_chem
    row["RE_pred_W"] = float(abs((cat["qnet_pred"] - src_p).mean()))
    row["RE_ref_W"] = float(abs((cat["qnet_true"] - src_t).mean()))
    return row


def print_table(table):
    for k, rows in table.items():
        print(f"\n===== {k} =====")
        for wn, r in rows.items():
            print(f"{wn:>8s} ({r['frames']:4d}) L4 {100 * r['eI_four']:.2f} L3 {100 * r['eI_three']:.2f} "
                  f"L2 {100 * r['eI_two']:.2f} L1 {100 * r['eI_one']:.2f} | I_glob {100 * r['eI_global']:.2f} "
                  f"G_glob {100 * r['eG_global']:.2f} | eQ {100 * r['eps_Qout']:.2f} "
                  f"RE_pred {r['RE_pred_W'] / 1e3:.2f} kW RE_ref {r['RE_ref_W'] / 1e3:.2f} kW", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", default=ml.PATH)
    p.add_argument("--model_path", default=ml.MODEL_PATH)
    p.add_argument("--widths", type=int, nargs="+", default=[16, 24, 32, 48])
    p.add_argument("--windows", type=int, nargs="+", default=[w[0] for w in WINDOWS])
    p.add_argument("--modes", nargs="+", default=["individual", "nested"])
    p.add_argument("--no_ssim", action="store_true")
    p.add_argument("--out_dir", default="./logs/heldout_eval")
    a = p.parse_args()
    ml.PATH, ml.MODEL_PATH = a.data_path, a.model_path
    os.makedirs(a.out_dir, exist_ok=True)
    wins = [w for w in WINDOWS if w[0] in a.windows]
    print("windows", wins, "widths", a.widths, "modes", a.modes, "data", ml.PATH, flush=True)
    allper = [(win, evaluate_window(win, a.widths, a.modes, a.out_dir, not a.no_ssim)) for win in wins]
    table = {}
    for w in a.widths:
        for m in a.modes:
            rows = {f"{win[0]}-{win[1]}": summarize([per[w][m]]) for win, per in allper}
            rows["All"] = summarize([per[w][m] for _, per in allper])
            table[f"{NAMES[w]}/{m}"] = rows
    tag = "_".join(str(w[0]) for w in wins) + "_" + "_".join(str(w) for w in a.widths)
    with open(f"{a.out_dir}/summary_{tag}.json", "w") as f:
        json.dump({"checkpoints": {NAMES[w]: CKPTS[w] for w in a.widths}, "table": table}, f, indent=1)
    print_table(table)


if __name__ == "__main__":
    main()
