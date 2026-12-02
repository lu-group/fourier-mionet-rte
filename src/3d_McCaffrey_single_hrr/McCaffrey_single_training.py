"""Train the Fourier-MIONet of one level on a fixed-HRR fire (Section 4.2).

Finer levels take the reference coarser solution as input.
    python McCaffrey_single_training.py --hrr 58 --level three --width 32 --iterations 300000 --batch_b 16
    python McCaffrey_single_training.py --demo --level four --width 16 --iterations 1000
"""
import os
import sys
import argparse
import numpy as np
import deepxde as dde
from utils import load_data, load_previous_level_data, level_points, build_inputs, PREV, Logger
from fourier_mionet3d import CONFIGS
from McCaffrey_single_model import deeponet_3d_fourier, MODEL_PATH, LOG_PATH

dde.backend.set_default_backend('pytorch')
dde.config.disable_xla_jit()


def main(level, hrr, width, iterations, batch_b, batch_t, modes1, modes2, modes3, nblocks, data_path=None, interp="linear", demo=False):
    if interp == "nearest" and level == "one":
        raise SystemExit("Level one is not interpolated; the nearest-neighbor models reuse the level-one model trained with --interp linear.")
    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(f"{LOG_PATH}/history", exist_ok=True)
    suffix = "_nearest" if interp == "nearest" else ""
    logger = Logger(f"{LOG_PATH}/log{hrr}_{level}_{width}_{modes1}_{modes2}_{modes3}_{nblocks}_{iterations}{suffix}.log")
    sys.stdout = logger

    # Eight 5 s windows, t = 20-60 s
    starts, ends = np.arange(20, 60, 5), np.arange(25, 65, 5)
    DATA_PATH = data_path or f"../../data/McCaffrey_single_hrr/McCaffrey{hrr}/"
    if demo:  # 58 kW, t = 20-25 s
        starts, ends = [20], [25]
        hrr = "58"
        DATA_PATH = data_path or "../../data/demo/McCaffrey58/"
    Xs_train, Is_train, Xs_test, Is_test, Gs_train, Gs_test, scaler = load_data(starts, ends, level, hrr, test_ratio=0.03, PATH=DATA_PATH, interp=interp)

    interp_pts = interp if level != "one" else "linear"
    points = level_points(level, hrr, DATA_PATH, starts, ends, interp_pts)
    Is_prev_train = Is_prev_test = points_prev = None
    if level != "four":
        Is_prev_train, Is_prev_test = load_previous_level_data(starts, ends, PREV[level], hrr, test_ratio=0.03, PATH=DATA_PATH, interp=interp)
        Is_prev_train /= scaler
        Is_prev_test /= scaler
        points_prev = level_points(PREV[level], hrr, DATA_PATH, starts, ends, interp_pts)
    X_train = build_inputs(level, Xs_train, Is_prev_train, points, points_prev)
    X_test = build_inputs(level, Xs_test, Is_prev_test, points, points_prev)
    del Xs_train, Is_prev_train
    print(X_train[0].shape, X_train[1].shape, X_train[2].shape, Is_train.shape, X_test[1].shape, Is_test.shape)

    # 10 test snapshots monitor the training.
    model = deeponet_3d_fourier(X_train, Is_train, (X_test[0][:10], X_test[1][:10], X_test[2]), Is_test[:10], level, hrr,
                            isRestore=False,
                            model_save_path = f"{MODEL_PATH}/model{hrr}_fourier_{level}_{width}_{modes1}_{modes3}_{nblocks}{suffix}",
                            output_dir = f"{LOG_PATH}/history",
                            activation = "swish",
                            batch_b = min(batch_b, len(Is_train)),
                            n = width,
                            modes1=modes1, modes2=modes2, modes3=modes3, nblocks=nblocks,
                            iterations = iterations)

    test_errors = []
    for i in range(len(Is_test)):
        predictions = model.predict((X_test[0][i:i+1], X_test[1][i:i+1], X_test[2]))
        test_errors.append(dde.metrics.mean_l2_relative_error(scaler*Is_test[i:i+1], scaler*predictions))
    print("Mean l2 relative error of testing dataset", np.mean(test_errors))
    logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--width",      type=int, default=32, help="Tiny 16, Small 24, Medium 32, Large 48 (Table F.8)")
    parser.add_argument("--level",      type=str, default="four", choices=["four", "three", "two", "one"])
    parser.add_argument("--hrr",        type=str, default="58")
    parser.add_argument("--iterations", type=int, default=300000)
    parser.add_argument("--batch_b",    type=int, default=16)
    parser.add_argument("--batch_t",    type=int, default=16, help="unused: all 16 directions are used in every batch")
    parser.add_argument("--modes1",     type=int, default=None, help="default: Table F.8 value for --width")
    parser.add_argument("--modes2",     type=int, default=None)
    parser.add_argument("--modes3",     type=int, default=None)
    parser.add_argument("--nblocks",    type=int, default=None)
    parser.add_argument("--data_path",  type=str, default=None, help="per-level .npz directory (default ../../data/McCaffrey_single_hrr/McCaffrey{hrr}/)")
    parser.add_argument("--interp",     type=str, default="linear", choices=["linear", "nearest"], help="data interpolation (Appendix C)")
    parser.add_argument("--demo",       action="store_true", help="use the small demo data in ../../data/demo/McCaffrey58/")
    args = parser.parse_args()
    m1, m2, m3, nb = CONFIGS[args.width]
    main(args.level, args.hrr, args.width, args.iterations, args.batch_b, args.batch_t,
         args.modes1 or m1, args.modes2 or m2, args.modes3 or m3, args.nblocks or nb, args.data_path, args.interp, args.demo)
