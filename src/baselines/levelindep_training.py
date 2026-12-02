"""G.3 Level-independent Fourier-MIONet: one model per level, without coarser-level input.

    python levelindep_training.py --level {four,three,two,one} --hrr 58 --width 32
"""
import argparse

import deepxde as dde

import baselines_common as bc

dde.backend.set_default_backend("pytorch")
dde.config.disable_xla_jit()

MODEL_PATH = "./model"
LOG_PATH = "./logs"


def main(level, hrr, width, iterations, batch_b, modes1, modes2, modes3, nblocks, data_path):
    bc.train_level(level, hrr, width, iterations, batch_b, modes1, modes2, modes3, nblocks, data_path,
                   MODEL_PATH=MODEL_PATH, LOG_PATH=LOG_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--level", type=str, default="four")
    parser.add_argument("--hrr", type=str, default="58")
    parser.add_argument("--iterations", type=int, default=300000)
    parser.add_argument("--batch_b", type=int, default=None, help="default: 16/16/16/8 for four/three/two/one")
    parser.add_argument("--data_path", type=str, default=bc.DATA_PATH)
    args = parser.parse_args()
    m1, m2, m3, nb = bc.MODE_MAP[args.width]
    main(args.level, args.hrr, args.width, args.iterations, args.batch_b or bc.BATCH_B[args.level],
         m1, m2, m3, nb, args.data_path)
