"""Nested testing of the Fourier-MIONet on a fixed-HRR fire (Section 4.2).

--coarse_source pred: each level takes the predicted coarser solution (Table 2).
--coarse_source true: each level takes the reference coarser solution (Table F.10).
Widths: --width1 (level four) ... --width4 (level one).
    python McCaffrey_nested_testing.py --hrr 58 --width1 32 --width2 32 --width3 32 --width4 32
    python McCaffrey_nested_testing.py --demo --width1 16 --width2 16 --width3 16 --width4 16 --iterations 1000
"""
import gc
import os
import sys
import argparse
import numpy as np
import torch
import deepxde as dde
from utils import (load_data, load_previous_level_data, level_points, level_grid, build_inputs,
                   compute_G_from_I_uniform_weights, nested_errors, LEVELS, PREV, SHAPES, NS, ssim3D, Logger)
from fourier_mionet3d import CONFIGS
from energy_conservation import analyze_energy
import McCaffrey_single_model
from McCaffrey_single_model import deeponet_3d_fourier

dde.backend.set_default_backend('pytorch')
dde.config.disable_xla_jit()

T_SCALER = 0.3*1500.0**4


def ssim_minmax(true, pred, shape):
    """3D SSIM, min-max normalized by the reference."""
    img1 = torch.from_numpy(true.reshape((1, 1) + shape))
    img2 = torch.from_numpy(pred.reshape((1, 1) + shape))
    lo, hi = img1.min(), img1.max()
    return ssim3D((img1 - lo) / (hi - lo), (img2 - lo) / (hi - lo)).numpy()


def load_model(hrr, starts, ends, width, level, prev_Is=None, PATH="../../data/McCaffrey_single_hrr/McCaffrey58/",
               coarse_source="pred", interp="linear", lowmem=False, iterations=300000):
    """Restore a level model and predict the test snapshots; prev_Is is the predicted coarser intensity."""
    Xs_train, Is_train, Xs_test, Is_test, Gs_train, Gs_test, scaler = load_data(starts, ends, level, hrr, test_ratio=0.03, PATH=PATH, interp=interp, lowmem=lowmem)
    interp_pts = interp if level != "one" else "linear"
    points = level_points(level, hrr, PATH, starts, ends, interp_pts)
    Is_prev_train = points_prev = None
    if level != "four":
        Is_prev_train, Is_prev_true = load_previous_level_data(starts, ends, PREV[level], hrr, test_ratio=0.03, PATH=PATH, interp=interp, lowmem=lowmem)
        Is_prev_train /= scaler
        # Same split, so Is_prev_true holds the same test snapshots.
        prev_Is = Is_prev_true / scaler if coarse_source == "true" else prev_Is
        points_prev = level_points(PREV[level], hrr, PATH, starts, ends, interp_pts)
    X_train = build_inputs(level, Xs_train, Is_prev_train, points, points_prev)
    X_test = build_inputs(level, Xs_test, prev_Is, points, points_prev)

    modes1, modes2, modes3, nblocks = CONFIGS[width]
    # Level one uses the model trained on linear data also for nearest (Appendix C).
    suffix = "_nearest" if interp == "nearest" and level != "one" else ""
    model = deeponet_3d_fourier(X_train, Is_train, (X_test[0][:10], X_test[1][:10], X_test[2]), Is_test[:10], level, hrr,
                            isRestore=True,
                            model_restore_path = f"{McCaffrey_single_model.MODEL_PATH}/model{hrr}_fourier_{level}_{width}_{modes1}_{modes3}_{nblocks}{suffix}-{iterations}.pt",
                            n = width,
                            modes1=modes1, modes2=modes2, modes3=modes3, nblocks=nblocks)
    del X_train, Is_train

    pred_test, test_errors = [], []
    with torch.no_grad():
        for i in range(len(Is_test)):
            predictions = model.predict((X_test[0][i:i+1], X_test[1][i:i+1], X_test[2]))
            test_errors.append(dde.metrics.mean_l2_relative_error(scaler*Is_test[i:i+1], scaler*predictions))
            pred_test.append(predictions)
    I_pred = np.concatenate(pred_test)
    shape = SHAPES[level]
    nx = int(np.prod(shape))
    Gs_pred = compute_G_from_I_uniform_weights(I_pred*scaler, NS, nx)
    ssims = [ssim_minmax(scaler*Is_test[i, s*nx:(s+1)*nx], scaler*I_pred[i, s*nx:(s+1)*nx], shape) for s in range(NS) for i in range(len(Is_test))]
    G_ssims = [ssim_minmax(Gs_test[i], Gs_pred[i], shape) for i in range(len(Gs_test))]
    print(f"Level {level}, {hrr} kW ({len(Is_test)} test snapshots, full level domain):")
    print("  Mean l2 relative error of I:", np.mean(test_errors), " Mean 3D SSIM of I:", np.mean(ssims))
    print("  L2 relative error of G:", dde.metrics.l2_relative_error(Gs_test, Gs_pred), " Mean 3D SSIM of G:", np.mean(G_ssims))

    if level == "one":
        # Global physical metrics on the Level-1 box
        T4 = X_test[1][..., -1].reshape((len(Is_test), nx))*T_SCALER
        kappa = X_test[1][..., -2].reshape((len(Is_test), nx))
        grid_x, grid_y, grid_z, _ = level_grid(level)
        analyze_energy(I_pred*scaler, Is_test*scaler, Gs_pred, Gs_test, T4, kappa, grid_x, grid_y, grid_z,
                       Q_chem=int(hrr)*1e3, name_suffix=f"{hrr} kW, level one")
    del model
    gc.collect()
    return I_pred, Is_test, Gs_pred, Gs_test, scaler


def main(hrr, width1, width2, width3, width4, data_path=None, coarse_source="pred", interp="linear", lowmem=False,
         iterations=300000, demo=False):
    os.makedirs(McCaffrey_single_model.LOG_PATH, exist_ok=True)
    stage = "nested" if coarse_source == "pred" else "perlevel"
    logger = Logger(f"{McCaffrey_single_model.LOG_PATH}/log_{stage}_{hrr}_{width1}_{width2}_{width3}_{width4}_{interp}.log")
    sys.stdout = logger
    DATA_PATH = data_path or f"../../data/McCaffrey_single_hrr/McCaffrey{hrr}/"
    starts, ends = np.arange(20, 60, 5), np.arange(25, 65, 5)
    if demo:  # 58 kW, t = 20-25 s
        starts, ends = [20], [25]
        hrr = "58"
        DATA_PATH = data_path or "../../data/demo/McCaffrey58/"
    print(f"coarse_source={coarse_source} ({stage} test), data={DATA_PATH}, models={McCaffrey_single_model.MODEL_PATH}")

    widths = dict(zip(LEVELS, [width1, width2, width3, width4]))
    I_pred, I_true, G_pred, G_true = {}, {}, {}, {}
    prev = None
    for level in LEVELS:
        I_pred[level], I_true[level], G_pred[level], G_true[level], scaler = load_model(
            hrr, starts, ends, widths[level], level, prev, PATH=DATA_PATH, coarse_source=coarse_source, interp=interp, lowmem=lowmem, iterations=iterations)
        prev = I_pred[level]

    I_errors, G_errors, eps_I, eps_G = nested_errors({k: v*scaler for k, v in I_true.items()}, {k: v*scaler for k, v in I_pred.items()}, G_true, G_pred)
    print("==================== Results Summary =========================")
    print("I errors by level (four, three, two, one):", I_errors)
    print("G errors by level (four, three, two, one):", G_errors)
    print("L2 Norm Error for I:", eps_I)
    print("L2 Norm Error for G:", eps_G)
    logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hrr",       type=str, default="58")
    parser.add_argument("--width1",    type=int, default=32, help="width of the level-four model")
    parser.add_argument("--width2",    type=int, default=32, help="width of the level-three model")
    parser.add_argument("--width3",    type=int, default=32, help="width of the level-two model")
    parser.add_argument("--width4",    type=int, default=32, help="width of the level-one model")
    parser.add_argument("--data_path", type=str, default=None, help="per-level .npz directory (default ../../data/McCaffrey_single_hrr/McCaffrey{hrr}/)")
    parser.add_argument("--model_path", type=str, default=None, help="checkpoint directory (default ./model)")
    parser.add_argument("--coarse_source", type=str, default="pred", choices=["pred", "true"],
                        help="'pred' = global nested inference; 'true' = individual per-level testing")
    parser.add_argument("--interp", type=str, default="linear", choices=["linear", "nearest"], help="data interpolation (Appendix C)")
    parser.add_argument("--lowmem", action="store_true", help="load only the test snapshots (+4 training snapshots); predictions unchanged")
    parser.add_argument("--iterations", type=int, default=300000, help="training iterations of the checkpoints to restore")
    parser.add_argument("--demo", action="store_true", help="use the small demo data in ../../data/demo/McCaffrey58/")
    args = parser.parse_args()
    if args.model_path:
        McCaffrey_single_model.MODEL_PATH = args.model_path
    main(args.hrr, args.width1, args.width2, args.width3, args.width4, args.data_path, args.coarse_source, args.interp, args.lowmem,
         args.iterations, args.demo)
