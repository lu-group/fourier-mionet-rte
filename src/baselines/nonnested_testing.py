"""G.1 Non-nested Fourier-MIONet: test on its own grid and interpolated onto the nested grids.

    python nonnested_testing.py --hrr 58 --width 32
"""
import argparse
import os
import sys
from datetime import datetime

import deepxde as dde

import baselines_common as bc
from baselines_common import Logger

dde.backend.set_default_backend("pytorch")
dde.config.disable_xla_jit()

MODEL_PATH = "./model"
LOG_PATH = "./logs"


def main(hrr, width, iterations, data_path):
    os.makedirs(LOG_PATH, exist_ok=True)
    logger = Logger(f"{LOG_PATH}/log_nonnested_{hrr}_{width}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log")
    sys.stdout = logger
    starts, ends = bc.STARTS, bc.ENDS

    pred4, dt, Is_test4, grid4, scaler, G4p, G4t = bc.load_model(
        hrr, starts, ends, width, "four", iterations, data_path, MODEL_PATH)

    preds, tests, Gp, Gt, grids = [pred4], [Is_test4], [G4p], [G4t], [grid4]
    for lv in ("three", "two", "one"):
        _, _, _, _, Xs_test0, Is_test0, _, Gs_test, _ = \
            bc.load_data(starts, ends, lv, hrr, test_ratio=0.03, PATH=data_path, n_show=20)
        if lv == "one":
            Xs_test0, Is_test0, Gs_test = bc.reorder_one(Xs_test0, Is_test0, Gs_test)
        p = bc.resample_flat(pred4, "four", lv)
        gx, gy, gz = bc.GRID[lv]
        print(f"=============== level-four prediction interpolated onto level {lv} ===============")
        Gs_pred, _ = bc.evaluate_level(p, Is_test0, Gs_test, gx, gy, gz, scaler, lv, hrr)
        preds.append(p)
        tests.append(Is_test0)
        Gp.append(Gs_pred)
        Gt.append(Gs_test)
        grids.append(bc.level_grid(lv))

    bc.evaluate_nested(preds, tests, Gp, Gt, grids, scaler, dts=[dt, 0.0, 0.0, 0.0])
    logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hrr", type=str, default="58")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=300000)
    parser.add_argument("--data_path", type=str, default=bc.DATA_PATH)
    args = parser.parse_args()
    main(args.hrr, args.width, args.iterations, args.data_path)
