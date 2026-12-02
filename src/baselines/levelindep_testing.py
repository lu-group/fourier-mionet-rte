"""G.3 Level-independent Fourier-MIONet: test the four levels.

    python levelindep_testing.py --hrr 58 --width 32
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
    logger = Logger(f"{LOG_PATH}/log_levelindep_{hrr}_{width}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log")
    sys.stdout = logger

    out = [bc.load_model(hrr, bc.STARTS, bc.ENDS, width, lv, iterations, data_path, MODEL_PATH) for lv in bc.LEVELS]
    preds, dts, tests, grids, scalers, Gp, Gt = zip(*out)
    bc.evaluate_nested(preds, tests, Gp, Gt, grids, scalers[0], dts=dts)
    logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hrr", type=str, default="58")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=300000)
    parser.add_argument("--data_path", type=str, default=bc.DATA_PATH)
    args = parser.parse_args()
    main(args.hrr, args.width, args.iterations, args.data_path)
