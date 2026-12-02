"""G.2 Nested 3D U-Net: nested inference with the predicted coarser level (Table G.13).

    python unet_nested_testing.py --hrr 58 --features 46
"""
import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import deepxde as dde

from unet3d import UNet3D, count_params, coord_channels, fields_to_unet, unet_to_I_flat, in_channels
import baselines_common as bc
from baselines_common import Logger

dde.backend.set_default_backend("pytorch")
torch.set_default_device("cpu")

LOG_PATH = "./logs"
MODEL_PATH = "./model"


def restore_unet(hrr, level, features, in_ch, device):
    path = f"{MODEL_PATH}/unet_{hrr}_{level}_f{features}.pt"
    ckpt = torch.load(path, map_location=device)
    assert ckpt["in_ch"] == in_ch, f"{level}: checkpoint in_ch={ckpt['in_ch']} != expected {in_ch}"
    model = UNet3D(ckpt["in_ch"], bc.NS, ckpt["features"], ckpt["depth"], out_transform="square").to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"  [{level}] restored {path}  (trained {ckpt.get('iterations')} iterations)")
    return model


def load_model(hrr, starts, ends, features, level, prev_Is=None, PATH=bc.DATA_PATH):
    """Predict and score one level; prev_Is is the coarser level's flat prediction."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gx, gy, gz = bc.GRID[level]
    prev_level = bc.PREV[level]

    _, _, _, _, Xs_test0, Is_test0, _, Gs_test, scaler = \
        bc.load_data(starts, ends, level, hrr, test_ratio=0.03, PATH=PATH)
    if level == "one":
        Xs_test0, Is_test0, Gs_test = bc.reorder_one(Xs_test0, Is_test0, Gs_test)

    k_te, T_te = fields_to_unet(Xs_test0[0], Xs_test0[1], level)
    parts = [coord_channels(level).expand(len(k_te), -1, -1, -1, -1), k_te, T_te]
    if prev_level is not None:
        pgx, pgy, pgz = bc.GRID[prev_level]
        prevI = torch.from_numpy(np.ascontiguousarray(prev_Is).reshape(len(prev_Is), bc.NS, pgx, pgy, pgz))
        parts.append(bc.build_resampler(prev_level, level)(prevI))
    inp = torch.cat(parts, dim=1)
    assert inp.shape[1] == in_channels(level)

    model = restore_unet(hrr, level, features, inp.shape[1], device)
    print(f"  [{level}] U-Net params: {count_params(model):,}  test frames={len(inp)}")

    pred_test = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        for i in range(len(inp)):
            pred_test.append(unet_to_I_flat(model(inp[i:i + 1].to(device))))
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.time() - t0) / max(len(inp), 1)
    print(f"Inference time per frame ({level}): {dt:.4f}s")
    pred_all = np.concatenate(pred_test, axis=0)

    print(f"=============== level {level} ===============")
    Gs_pred, _ = bc.evaluate_level(pred_all, Is_test0, Gs_test, gx, gy, gz, scaler, level, hrr)
    return pred_all, dt, Is_test0, bc.level_grid(level), scaler, Gs_pred, Gs_test


def main(hrr, features, data_path):
    os.makedirs(LOG_PATH, exist_ok=True)
    logger = Logger(f"{LOG_PATH}/log_unet_nested_{hrr}_{features}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log")
    sys.stdout = logger
    starts, ends = bc.STARTS, bc.ENDS

    out, prev = [], None
    for lv in bc.LEVELS:
        out.append(load_model(hrr, starts, ends, features, lv, prev, data_path))
        prev = out[-1][0]
    preds, dts, tests, grids, scalers, Gp, Gt = zip(*out)
    bc.evaluate_nested(preds, tests, Gp, Gt, grids, scalers[0], dts=dts)
    logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hrr", type=str, default="58")
    parser.add_argument("--features", type=int, default=46)
    parser.add_argument("--data_path", default=bc.DATA_PATH)
    args = parser.parse_args()
    main(args.hrr, args.features, args.data_path)
