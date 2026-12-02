"""Test the variable-HRR nested Fourier-MIONet on the fixed-HRR fires (Section 4.3, Tables 3-4).

Also reports the inference time of each level. Widths: --width1 (four) ... --width4 (one);
iterations: --iterations1 (one) ... --iterations4 (four).
    python McCaffreyAll_nested_testing_fixed.py --hrr 58 --width1 32 --width2 32 --width3 32 --width4 32 \
        --iterations1 35000 --iterations2 4400 --iterations3 2200 --iterations4 30000
"""
import os
import sys
import time
import argparse
import numpy as np
import torch
import deepxde as dde
sys.path.append("../3d_McCaffrey_single_hrr")  # shared model and data utilities
from utils import (load_data, level_points, level_grid, build_inputs, compute_G_from_I_uniform_weights, nested_errors,
                   LEVELS, PREV, SHAPES, NS, Logger)
from fourier_mionet3d import CONFIGS
from energy_conservation import analyze_energy
import McCaffreyAll_model_loader as ml

dde.backend.set_default_backend('pytorch')
dde.config.disable_xla_jit()

T_SCALER = 0.3*1500.0**4


def inference_time(net, X, n_warmup=5, n_runs=10):
    n_runs = min(n_runs, len(X[0]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.to(device).eval()
    X0 = torch.from_numpy(X[0][:n_runs]).to(device)
    X1 = torch.from_numpy(X[1][:n_runs]).to(device)
    X2 = torch.from_numpy(X[2]).to(device)
    with torch.no_grad():
        for _ in range(n_warmup):
            net((X0[:1], X1[:1], X2))
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for i in range(n_runs):
            net((X0[i:i+1], X1[i:i+1], X2))
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.time() - t0)/n_runs


def test_on_fixed_hrr(starts, ends, model, fixed_hrr, level, prev_Is=None, DATA_PATH=""):
    """Predict the fixed-HRR test snapshots of one level; prev_Is is the predicted coarser level."""
    Xs_train, Is_train, Xs_test, Is_test, Gs_train, Gs_test, scaler = load_data(starts, ends, level, fixed_hrr, test_ratio=0.03, PATH=DATA_PATH, lowmem=True)
    X_test = build_inputs(level, Xs_test, prev_Is, level_points(level), level_points(PREV[level]) if level != "four" else None)

    dt = inference_time(model.net, X_test)
    print(f"Inference time (batch=1): {dt:.4f}s")

    pred_test, test_errors = [], []
    with torch.no_grad():
        for i in range(len(Is_test)):
            predictions = model.predict((X_test[0][i:i+1], X_test[1][i:i+1], X_test[2]))
            test_errors.append(dde.metrics.mean_l2_relative_error(scaler*Is_test[i:i+1], scaler*predictions))
            pred_test.append(predictions)
    I_pred = np.concatenate(pred_test)
    nx = int(np.prod(SHAPES[level]))
    Gs_pred = compute_G_from_I_uniform_weights(I_pred*scaler, NS, nx)
    print(f"Level {level}, {fixed_hrr} kW: mean l2 relative error of I {np.mean(test_errors)}, "
          f"l2 relative error of G {dde.metrics.l2_relative_error(Gs_test, Gs_pred)} (full level domain)")

    if level == "one":
        T4 = X_test[1][..., -1].reshape((len(Is_test), nx))*T_SCALER
        kappa = X_test[1][..., -2].reshape((len(Is_test), nx))
        grid_x, grid_y, grid_z, _ = level_grid(level)
        analyze_energy(I_pred*scaler, Is_test*scaler, Gs_pred, Gs_test, T4, kappa, grid_x, grid_y, grid_z,
                       Q_chem=int(fixed_hrr)*1e3, name_suffix=f"{fixed_hrr} kW, level one")
    torch.cuda.empty_cache()
    return I_pred, dt, Is_test, scaler, Gs_pred, Gs_test


def load_model(hrr, width, level, model_iterations, prev_Is=None, data_path=None):
    modes1, modes2, modes3, nblocks = CONFIGS[width]
    # Only the file list is needed for inference.
    starts, ends = [245] + ml.STARTS_TEST, [250] + ml.ENDS_TEST
    model = ml.deeponet_3d_fourier_loader([(ml.PATH, np.array(starts), np.array(ends))], [PREV[level], level],
                                isRestore=True,
                                model_restore_path = f"{ml.MODEL_PATH}/model_all_fourier_{level}_{width}_{model_iterations}-{model_iterations}.pt",
                                n = width,
                                modes1=modes1, modes2=modes2, modes3=modes3, nblocks=nblocks)
    DATA_PATH = data_path or f"../../data/McCaffrey_single_hrr/McCaffrey{hrr}/"
    out = test_on_fixed_hrr(np.arange(20, 60, 5), np.arange(25, 65, 5), model, hrr, level, prev_Is, DATA_PATH=DATA_PATH)
    model.data.close()
    return out


def main(hrr, width1, width2, width3, width4, iterations1, iterations2, iterations3, iterations4, data_path=None):
    os.makedirs(ml.LOG_PATH, exist_ok=True)
    logger = Logger(f"{ml.LOG_PATH}/log_all_to_fixed_nested_{hrr}_{width1}_{width2}_{width3}_{width4}.log")
    sys.stdout = logger

    widths = dict(zip(LEVELS, [width1, width2, width3, width4]))
    iters = dict(zip(LEVELS, [iterations4, iterations3, iterations2, iterations1]))
    I_pred, I_true, G_pred, G_true, dts = {}, {}, {}, {}, {}
    prev = None
    for level in LEVELS:
        I_pred[level], dts[level], I_true[level], scaler, G_pred[level], G_true[level] = load_model(
            hrr, widths[level], level, iters[level], prev, data_path)
        prev = I_pred[level]

    I_errors, G_errors, eps_I, eps_G = nested_errors({k: v*scaler for k, v in I_true.items()}, {k: v*scaler for k, v in I_pred.items()}, G_true, G_pred)
    print("==================== Results Summary =========================")
    print("I errors by level (four, three, two, one):", I_errors)
    print("G errors by level (four, three, two, one):", G_errors)
    print("L2 Norm Error for I:", eps_I)
    print("L2 Norm Error for G:", eps_G)
    print("Time taken for each model (four, three, two, one):", [dts[l] for l in LEVELS], "Total time:", sum(dts.values()), "seconds")
    logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hrr",         type=int, default=58)
    parser.add_argument("--width1",      type=int, default=32, help="width of the level-four model")
    parser.add_argument("--width2",      type=int, default=32, help="width of the level-three model")
    parser.add_argument("--width3",      type=int, default=32, help="width of the level-two model")
    parser.add_argument("--width4",      type=int, default=32, help="width of the level-one model")
    parser.add_argument("--iterations1", type=int, default=35000, help="checkpoint iteration of the level-one model")
    parser.add_argument("--iterations2", type=int, default=4400, help="checkpoint iteration of the level-two model")
    parser.add_argument("--iterations3", type=int, default=2200, help="checkpoint iteration of the level-three model")
    parser.add_argument("--iterations4", type=int, default=30000, help="checkpoint iteration of the level-four model")
    parser.add_argument("--data_path",   type=str, default=None, help="fixed-HRR per-level .npz directory (default ../../data/McCaffrey_single_hrr/McCaffrey{hrr}/)")
    parser.add_argument("--model_path",  type=str, default=None, help="checkpoint directory (default ./model)")
    args = parser.parse_args()
    if args.model_path:
        ml.MODEL_PATH = args.model_path
    main(args.hrr, args.width1, args.width2, args.width3, args.width4,
         args.iterations1, args.iterations2, args.iterations3, args.iterations4, args.data_path)
