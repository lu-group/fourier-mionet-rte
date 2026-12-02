"""Train the Fourier-MIONet of one level on the variable-HRR dataset (Section 4.3).

Training runs in stages: --prev_iter/--model_iter continue from a checkpoint, and
--n_epochs sets the iterations to n_epochs passes over the 17,598 training snapshots.
    python McCaffreyAll_training.py --level one --width 32 --iterations 35000 --batch_b 16
    python McCaffreyAll_training.py --level one --width 32 --prev_iter 35000 --model_iter 35000 \
        --n_epochs 2 --batch_b 16 --save_period 5000 --save_all
"""
import os
import sys
import math
import random
import argparse
import numpy as np
import deepxde as dde
sys.path.append("../3d_McCaffrey_single_hrr")  # shared model and data utilities
from fourier_mionet3d import CONFIGS
from utils import PREV, Logger
from McCaffreyAll_model_loader import (deeponet_3d_fourier_loader, PATH, MODEL_PATH, LOG_PATH,
                                       STARTS_TRAIN, ENDS_TRAIN, STARTS_TEST, ENDS_TEST)

dde.backend.set_default_backend('pytorch')
dde.config.disable_xla_jit()

N_TRAIN_SNAPSHOTS = 17598


def main(level, width, iterations, prev_iter, model_iter, batch_b, batch_t, modes1, modes2, modes3, nblocks,
         data_path=PATH, save_better_only=True, save_period=1000):
    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(f"{LOG_PATH}/history", exist_ok=True)
    logger = Logger(f"{LOG_PATH}/log_{level}_{width}_{iterations}_{prev_iter}_{model_iter}.log")
    sys.stdout = logger

    # Training windows in a fixed random order, followed by the six held-out test windows.
    paired_lists = list(zip(STARTS_TRAIN, ENDS_TRAIN))
    random.seed(42)
    random.shuffle(paired_lists)
    shuffled_starts, shuffled_ends = zip(*paired_lists)
    starts = list(shuffled_starts) + STARTS_TEST
    ends = list(shuffled_ends) + ENDS_TEST
    print(starts, ends, len(starts), len(ends))

    levels = [PREV[level], level]
    isContinue = prev_iter is not None
    model = deeponet_3d_fourier_loader([(data_path, np.array(starts), np.array(ends))], levels,
                                isRestore=False, isContinue=isContinue,
                                model_restore_path = f"{MODEL_PATH}/model_all_fourier_{level}_{width}_{prev_iter}-{model_iter}.pt",
                                model_save_path = f"{MODEL_PATH}/model_all_fourier_{level}_{width}_{iterations}",
                                output_dir = f"{LOG_PATH}/history",
                                activation = "swish",
                                batch_b = batch_b,
                                n = width,
                                modes1=modes1, modes2=modes2, modes3=modes3, nblocks=nblocks,
                                iterations = iterations,
                                save_better_only = save_better_only,
                                save_period = save_period)
    logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--width",      type=int, default=32, help="Tiny 16, Small 24, Medium 32, Large 48 (Table F.8)")
    parser.add_argument("--level",      type=str, default="four", choices=["four", "three", "two", "one"])
    parser.add_argument("--iterations", type=int, default=150000)
    parser.add_argument("--n_epochs",   type=int, default=0, help="if > 0: iterations = ceil(n_epochs * 17598 / batch_b)")
    parser.add_argument("--prev_iter",  type=int, default=None, help="continue from model_all_fourier_{level}_{width}_{prev_iter}-{model_iter}.pt")
    parser.add_argument("--model_iter", type=int, default=None)
    parser.add_argument("--batch_b",    type=int, default=16)
    parser.add_argument("--batch_t",    type=int, default=16, help="unused: all 16 directions are used in every batch")
    parser.add_argument("--modes1",     type=int, default=None, help="default: Table F.8 value for --width")
    parser.add_argument("--modes2",     type=int, default=None)
    parser.add_argument("--modes3",     type=int, default=None)
    parser.add_argument("--nblocks",    type=int, default=None)
    parser.add_argument("--save_period", type=int, default=1000, help="checkpoint period")
    parser.add_argument("--save_all",   action="store_true", help="save every checkpoint instead of only those with a lower training loss")
    parser.add_argument("--data_path",  type=str, default=PATH)
    args = parser.parse_args()
    iterations = math.ceil(args.n_epochs * N_TRAIN_SNAPSHOTS / args.batch_b) if args.n_epochs > 0 else args.iterations
    model_iter = args.model_iter if args.model_iter is not None else args.prev_iter
    m1, m2, m3, nb = CONFIGS[args.width]
    main(args.level, args.width, iterations, args.prev_iter, model_iter, args.batch_b, args.batch_t,
         args.modes1 or m1, args.modes2 or m2, args.modes3 or m3, args.nblocks or nb,
         args.data_path, not args.save_all, args.save_period)
