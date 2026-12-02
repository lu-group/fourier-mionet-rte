"""Fourier-MIONet of one level on the variable-HRR dataset (Section 4.3).

The training windows are streamed one file at a time; the next file is loaded in the background.
"""
import gc
import os
import time
import numpy as np
import scipy
import torch
import deepxde as dde
from deepxde.data.data import Data
from concurrent.futures import ProcessPoolExecutor
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate
import sys
sys.path.append("../3d_McCaffrey_single_hrr")  # shared model and data utilities
from utils import level_grid, build_inputs, SHAPES, PREV, NS, count_model_params
from fourier_mionet3d import fourier_mionet_3d

PATH = "../../data/McCaffrey_variable_hrr/"
MODEL_PATH = "./model"
LOG_PATH = "./logs"
SCALER = scipy.constants.Stefan_Boltzmann*(1500.0**4)/50
T_SCALER = 0.3*1500.0**4

# Six held-out test windows; all others are for training.
STARTS_TEST = [30, 60, 125, 170, 205, 225]
ENDS_TEST = [35, 65, 130, 175, 210, 230]
STARTS_TRAIN = [10, 15, 20, 25, 35, 40, 45, 50, 55, 65, 70, 75, 80,
                82, 85, 87, 90, 95, 100, 105, 110, 115, 120, 130,
                135, 140, 145, 150, 155, 160, 165, 175, 180, 185,
                190, 195, 200, 210, 215, 220, 230, 235, 240, 245]
ENDS_TRAIN = [15, 20, 25, 30, 40, 45, 50, 55, 60, 70, 75, 80, 82,
              85, 87, 90, 95, 100, 105, 110, 115, 120, 125, 135,
              140, 145, 150, 155, 160, 165, 170, 180, 185, 190,
              195, 200, 205, 215, 220, 225, 235, 240, 245, 250]


def data_file(path, level, start, end):
    return f"{path}firefoam_{level}_{start}_{end}.npz"


def read_level_files(files, files_pre, level, load_G=False):
    """Read and preprocess the window files of one level and its coarser level."""
    datals = [np.load(f) for f in files]
    datals_pre = [np.load(f) for f in files_pre] if files_pre else None
    X_trunk = datals[0]["X_trunk"]
    if level == "one":
        _, _, _, idx = level_grid(level)
        kappas = np.concatenate([d["X_branch1"][:, idx] for d in datals], axis=0)
        Ts = np.concatenate([d["X_branch2"][:, idx] for d in datals], axis=0)
        Is = np.concatenate([d["Is"] for d in datals], axis=0)
        Is = Is.reshape((len(Ts), NS, -1))[:, :, idx].reshape((len(Ts), -1))
        Gs = np.concatenate([d["Gs"][:, idx] for d in datals], axis=0) if load_G else None
    else:
        kappas = np.concatenate([d["X_branch1"] for d in datals], axis=0)
        Ts = np.concatenate([d["X_branch2"] for d in datals], axis=0)
        Is = np.concatenate([d["Is"] for d in datals], axis=0)
        Gs = np.concatenate([d["Gs"] for d in datals], axis=0) if load_G else None
    Is_pre = np.concatenate([d["Is"] for d in datals_pre], axis=0) if datals_pre else None
    Ts = (Ts**4) / T_SCALER
    Is /= SCALER
    if Is_pre is not None:
        Is_pre /= SCALER
    return kappas, Ts, Is, Is_pre, Gs, X_trunk


def level_points(level):
    if level is None:
        return None
    grid_x, grid_y, grid_z, _ = level_grid(level)
    return np.vstack((grid_x, grid_y, grid_z)).T.reshape(SHAPES[level] + (3,))


class McCaffreySingleDataset(Dataset):
    """Snapshots of the given window files of one level, as torch tensors (X_branch1, X_branch2), I."""

    def __init__(self, data_files, data_files_pre, level, shuffle=True, load_G=False):
        kappas, Ts, Is, Is_pre, Gs, X_trunk = read_level_files(data_files, data_files_pre, level, load_G)
        if shuffle:
            indices = np.arange(len(Is))
            np.random.shuffle(indices)
            kappas, Ts, Is = kappas[indices], Ts[indices], Is[indices]
            if Is_pre is not None:
                Is_pre = Is_pre[indices]
        X_b1, X_b2, X_t = build_inputs(level, (kappas, Ts, X_trunk), Is_pre, level_points(level), level_points(PREV[level]))
        self.X_branch1 = torch.tensor(X_b1, dtype=torch.float32, device='cpu')
        self.X_branch2 = torch.tensor(X_b2, dtype=torch.float32, device='cpu')
        self.X_trunk = torch.tensor(X_t, dtype=torch.float32, device='cpu')
        self.Is = torch.tensor(Is, dtype=torch.float32, device='cpu')
        self.Gs = Gs

    def __len__(self):
        return len(self.Is)

    def __getitem__(self, idx):
        return (self.X_branch1[idx], self.X_branch2[idx]), self.Is[idx]

    def get_trunk(self):
        return self.X_trunk


def _prepare_data_in_worker(args):
    data_file, data_file_pre, level = args
    t0 = time.time()
    train_dataset = McCaffreySingleDataset([data_file], [data_file_pre] if data_file_pre else None, level)
    print(f"[{os.getpid()}] loaded {os.path.basename(data_file)} in {time.time() - t0:.2f} s")
    gc.collect()
    return train_dataset


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _collate_to_device(batch):
    (X_b1, X_b2), I = default_collate(batch)
    return ((X_b1.to(DEVICE), X_b2.to(DEVICE)), I.to(DEVICE))


class QuadrupleCartesianProdLoader(Data):
    """deepxde Data streaming the training windows file by file."""

    def __init__(self, data_paths, levels):
        self.data_paths = data_paths
        self.levels = levels
        self.level = levels[1]
        self.file_list_pre, self.file_list, self.file_test_pre, self.file_test = self._get_file_list()
        self.nfs = len(self.file_list)
        self.current_file_idx = 0
        self.train_iter = None
        self.device = torch.device(DEVICE)
        self.executor = ProcessPoolExecutor(max_workers=1)
        self.future = None
        self._test_data_cache = None

    def _get_file_list(self):
        level_pre, level = self.levels
        path, starts, ends = self.data_paths[0]
        # The last six windows are the held-out test windows.
        test_indices = {44, 45, 46, 47, 48, 49} if len(starts) > 49 else {0, 1, 2, 3, 4, 5}
        train = [(s, e) for i, (s, e) in enumerate(zip(starts, ends)) if i not in test_indices]
        test = [(s, e) for i, (s, e) in enumerate(zip(starts, ends)) if i in test_indices]
        file_list = [data_file(path, level, s, e) for s, e in train]
        file_test = [data_file(path, level, s, e) for s, e in test]
        file_list_pre = [data_file(path, level_pre, s, e) for s, e in train] if level_pre else None
        file_test_pre = [data_file(path, level_pre, s, e) for s, e in test] if level_pre else None
        print(f"Training files: {len(file_list)}, test files: {len(file_test)}")
        return file_list_pre, file_list, file_test_pre, file_test

    def losses(self, targets, outputs, loss_fn, inputs, model, aux=None):
        return loss_fn(targets, outputs)

    def _submit_next_load(self):
        if self.current_file_idx >= self.nfs:
            print("----- All files processed. Looping back to the beginning. -----")
            self.current_file_idx = 0
        data_file = self.file_list[self.current_file_idx]
        data_file_pre = self.file_list_pre[self.current_file_idx] if self.file_list_pre else None
        self.future = self.executor.submit(_prepare_data_in_worker, (data_file, data_file_pre, self.level))
        self.current_file_idx += 1

    def train_next_batch(self, batch_size=None):
        if self.train_iter is None:
            if self.future is None:
                self._submit_next_load()
            train_dataset = self.future.result()
            generator = torch.Generator(device=DEVICE)
            generator.manual_seed(42)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False,
                                      generator=generator, collate_fn=_collate_to_device)
            self.train_iter = iter(train_loader)
            self.X_trunk = train_dataset.get_trunk()
            self._submit_next_load()
        try:
            (X_b1, X_b2), I = next(self.train_iter)
            self.train_x, self.train_y = (X_b1, X_b2, self.X_trunk), I
            return self.train_x, self.train_y
        except StopIteration:
            self.train_iter = None
            return self.train_next_batch(batch_size)

    def close(self):
        self.executor.shutdown(wait=False)

    def test(self):
        # Five held-out snapshots, only to monitor the training.
        if self._test_data_cache is None:
            file_pre = [self.file_test_pre[-1]] if self.file_test_pre else None
            test_dataset = McCaffreySingleDataset([self.file_test[-1]], file_pre, self.level)
            self.test_x = (test_dataset.X_branch1[:5], test_dataset.X_branch2[:5], test_dataset.X_trunk)
            self.test_y = test_dataset.Is[:5]
            self._test_data_cache = (self.test_x, self.test_y)
        return self._test_data_cache


def load_test_dataset(data_paths, levels, test_indices={1, 2, 3, 4, 5, 6}):
    """Unshuffled snapshots of the windows `test_indices` of data_paths (held-out evaluation)."""
    path, starts, ends = data_paths[0]
    level_pre, level = levels
    sel = [i for i in range(len(starts)) if i in test_indices]
    files = [data_file(path, level, starts[i], ends[i]) for i in sel]
    files_pre = [data_file(path, level_pre, starts[i], ends[i]) for i in sel] if level_pre else None
    ds = McCaffreySingleDataset(files, files_pre, level, shuffle=False, load_G=True)
    return (ds.X_branch1, ds.X_branch2, ds.X_trunk), ds.Is, ds.Gs


def deeponet_3d_fourier_loader(data_paths, levels=["three", "two"],
                     isRestore=False, isContinue=False,
                     model_restore_path = f"{MODEL_PATH}/model_all_fourier_two_32_4400-4400.pt",
                     model_save_path = f"{MODEL_PATH}/model_all_fourier_two_32",
                     output_dir = f"{LOG_PATH}/history",
                     activation = "swish",
                     batch_b = 16,
                     n = 32,
                     modes1=8, modes2=8, modes3=8, nblocks=2,
                     iterations = 300000,
                     optimizer ="adam",
                     save_better_only=True,
                     save_period=1000):
    """isRestore: load a trained model for inference. isContinue: resume training from model_restore_path."""
    level = levels[-1]
    data = QuadrupleCartesianProdLoader(data_paths, levels)
    net = fourier_mionet_3d(level, n, modes1, modes2, modes3, nblocks, activation)
    print("# Parameters (deepxde, real):", count_model_params(net))

    if optimizer=="adam":
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    model = dde.Model(data, net)
    model.compile(optimizer, decay=("inverse time", max(1, iterations // 100), 1e-3), metrics=["l2 relative error"])
    if isRestore:
        model.restore(model_restore_path, device=None if torch.cuda.is_available() else "cpu")
        print("Model restored from: ", model_restore_path)
    else:
        if isContinue:
            model.restore(model_restore_path, device=None if torch.cuda.is_available() else "cpu")
            print("Model restored from: ", model_restore_path)
        print("Batch size of branch:", batch_b, ", Optimizer:", optimizer, ", #Iterations:", iterations)
        # Checkpoints are selected by the training loss, not the held-out windows.
        checkpointer = dde.callbacks.ModelCheckpoint(model_save_path, save_better_only=save_better_only, period=save_period)
        losshistory, train_state = model.train(iterations=iterations, batch_size=batch_b, display_every=100, callbacks=[checkpointer], model_save_path=model_save_path)
        data.close()
        dde.utils.save_loss_history(losshistory, f"{output_dir}/{model_save_path.split('/')[-1]}_loss.dat")
    return model
