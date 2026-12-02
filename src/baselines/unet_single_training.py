"""G.2 Nested 3D U-Net: train one level; finer levels take the reference coarser intensity.

    python unet_single_training.py --level {four,three,two,one} --hrr 58 --features 46
"""
import argparse
import os
import time

import torch
from torch.utils.data import TensorDataset, DataLoader

from unet3d import UNet3D, count_params, coord_channels, fields_to_unet, I_to_unet, in_channels
import baselines_common as bc

# deepxde sets the default device to cuda; the shuffling DataLoader needs its indices on cpu.
torch.set_default_device("cpu")

MODEL_PATH = "./model"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True, choices=["four", "three", "two", "one"])
    ap.add_argument("--hrr", default="58")
    ap.add_argument("--features", type=int, default=46, help="U-Net base width")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--iterations", type=int, default=300000)
    ap.add_argument("--batch", type=int, default=None, help="default: 16/16/16/8 for four/three/two/one")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--log_every", type=int, default=2000)
    ap.add_argument("--data_path", default=bc.DATA_PATH)
    args = ap.parse_args()

    os.makedirs(MODEL_PATH, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch = args.batch or bc.BATCH_B[args.level]
    print(f"level={args.level} hrr={args.hrr} device={device} features={args.features} "
          f"depth={args.depth} iterations={args.iterations} batch={batch}")

    starts, ends = bc.STARTS, bc.ENDS
    prev_level = bc.PREV[args.level]

    Xs_train, Is_train, Xs_test, Is_test, Xs_test0, Is_test0, Gs_train, Gs_test, scaler = \
        bc.load_data(starts, ends, args.level, args.hrr, test_ratio=0.03, PATH=args.data_path)
    if args.level == "one":
        Xs_train, Is_train, Gs_train = bc.reorder_one(Xs_train, Is_train, Gs_train)

    k_tr, T_tr = fields_to_unet(Xs_train[0], Xs_train[1], args.level)
    I_tr = I_to_unet(Is_train, args.level)
    coords = coord_channels(args.level).to(device)

    if prev_level is None:
        ds = TensorDataset(k_tr, T_tr, I_tr)
        resample = None
    else:
        pgx, pgy, pgz = bc.GRID[prev_level]
        Is_prev_train, _ = bc.load_previous_level_data(
            starts, ends, prev_level, args.hrr, test_ratio=0.03, PATH=args.data_path)
        Is_prev_train /= scaler      # coarse intensity in the units of the normalized target
        prevI_tr = torch.tensor(Is_prev_train.reshape(len(Is_prev_train), bc.NS, pgx, pgy, pgz),
                                dtype=torch.float32, device="cpu")
        resample = bc.build_resampler(prev_level, args.level)
        ds = TensorDataset(k_tr, T_tr, prevI_tr, I_tr)
    in_ch = in_channels(args.level)

    loader = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=2,
                        drop_last=True, persistent_workers=True)

    model = UNet3D(in_ch, bc.NS, args.features, args.depth, out_transform="square").to(device)
    print(f"# U-Net parameters: {count_params(model):,}  (in_ch={in_ch})")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    # inverse-time decay, matching deepxde decay=("inverse time", iterations//1000, 1e-1)
    decay_steps = max(args.iterations // 1000, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / (1.0 + 1e-1 * s / decay_steps))
    lossfn = torch.nn.MSELoss()

    model.train()
    t0, step, running, seen = time.time(), 0, 0.0, 0
    while step < args.iterations:
        for batch_data in loader:
            if step >= args.iterations:
                break
            if prev_level is None:
                k, T, y = [b.to(device, non_blocking=True) for b in batch_data]
                x = torch.cat([coords.expand(len(k), -1, -1, -1, -1), k, T], dim=1)
            else:
                k, T, prevI, y = [b.to(device, non_blocking=True) for b in batch_data]
                x = torch.cat([coords.expand(len(k), -1, -1, -1, -1), k, T, resample(prevI)], dim=1)
            opt.zero_grad(set_to_none=True)
            loss = lossfn(model(x), y)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item() * len(y)
            seen += len(y)
            step += 1
            if step % args.log_every == 0:
                print(f"  step {step:7d}/{args.iterations}  mse={running / seen:.6e}  "
                      f"lr={sched.get_last_lr()[0]:.2e}  ({time.time() - t0:.0f}s)", flush=True)
                running, seen = 0.0, 0

    path = f"{MODEL_PATH}/unet_{args.hrr}_{args.level}_f{args.features}.pt"
    torch.save({"state_dict": model.state_dict(), "in_ch": in_ch, "features": args.features,
                "depth": args.depth, "level": args.level, "hrr": args.hrr,
                "iterations": args.iterations}, path)
    print(f"saved -> {path}  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
