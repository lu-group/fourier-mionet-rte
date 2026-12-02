"""G.1 Non-nested Fourier-MIONet: one model on the full-domain level-four grid (30^3).

    python nonnested_training.py --hrr 58 --width 32
"""
import argparse

import deepxde as dde

import baselines_common as bc

dde.backend.set_default_backend("pytorch")
dde.config.disable_xla_jit()

MODEL_PATH = "./model"
LOG_PATH = "./logs"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hrr", type=str, default="58")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=300000)
    parser.add_argument("--batch_b", type=int, default=16)
    parser.add_argument("--data_path", type=str, default=bc.DATA_PATH)
    args = parser.parse_args()
    m1, m2, m3, nb = bc.MODE_MAP[args.width]
    bc.train_level("four", args.hrr, args.width, args.iterations, args.batch_b, m1, m2, m3, nb,
                   args.data_path, MODEL_PATH=MODEL_PATH, LOG_PATH=LOG_PATH)
