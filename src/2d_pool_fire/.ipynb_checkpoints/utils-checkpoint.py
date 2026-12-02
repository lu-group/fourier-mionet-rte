"""Shared utilities of the 2D pool fire problem (Section 4.1): data loading and preprocessing,
the MIONet data format and network, Table 1 metrics, parameter counting and logging."""
import sys
from math import exp

import numpy as np
import scipy
import torch
import torch.nn.functional as F
import deepxde as dde
from sklearn.decomposition import PCA
from deepxde.data.data import Data
from deepxde.data.sampler import BatchSampler
from deepxde.nn.pytorch.fnn import FNN
from deepxde.nn.nn import NN
from deepxde.nn import activations


def data_preprocess(X_train, I_train, X_test, I_test, scale_param=1, scale_type="constant"):
    assert scale_type == "constant"
    print(X_train[0].max(), X_train[1].max(), X_train[-1].max(), I_train.max())
    T_scaler = 0.3*1500.0**4
    scaler = scipy.constants.Stefan_Boltzmann*(1500.0**4)/30
    X_train_1 = (X_train[1]**4/T_scaler)*scale_param
    X_test_1 = (X_test[1]**4/T_scaler)*scale_param
    X_train = (X_train[0]*scale_param, X_train_1, X_train[-1])
    X_test = (X_test[0]*scale_param, X_test_1, X_test[-1])
    I_train = (I_train/scaler)*scale_param
    I_test = (I_test/scaler)*scale_param
    k_scaler = None
    print(X_train[0].max(), X_train[1].max(), X_train[-1].max(), I_train.max())
    return X_train, I_train, X_test, I_test, T_scaler, k_scaler, scaler


def perform_pca(X_train, I_train, X_test, I_test, n_pca):
    n_desired = n_pca**2
    pca_train_0, pca_train_1 = PCA(n_components=n_desired, svd_solver ='randomized').fit(X_train[0]), PCA(n_components=n_desired, svd_solver ='randomized').fit(X_train[1])
    print("Explained variance ratio:", np.sum(pca_train_0.explained_variance_ratio_))
    X_train_pca, X_test_pca = (pca_train_0.transform(X_train[0]), pca_train_1.transform(X_train[1]), X_train[-1]),(pca_train_0.transform(X_test[0]), pca_train_1.transform(X_test[1]), X_test[-1])
    print("After PCA:", X_train_pca[0].shape, X_test_pca[0].shape)
    return X_train_pca, I_train, X_test_pca, I_test


def resplit_data(Xs_train, Is_train, Xs_test, Is_test, Gs_train, Gs_test, ratio = 0.9):
    """Concatenate the saved train/test sets and split them again at `ratio`."""
    (X_branch1_train, X_branch2_train, X_trunk_train), Is_train, (X_branch1_test, X_branch2_test, X_trunk_test), Is_test = Xs_train, Is_train, Xs_test, Is_test
    X_branch1 = np.vstack((X_branch1_train, X_branch1_test))
    X_branch2 = np.vstack((X_branch2_train, X_branch2_test))
    Is = np.vstack((Is_train, Is_test))
    Gs = np.vstack((Gs_train, Gs_test))
    print(X_branch1.shape, X_branch2.shape, X_trunk_train.shape, Is.shape, Gs.shape)
    tol_nk = X_branch1.shape[0]
    train_nk = int(tol_nk*ratio)
    Xs_train, Is_train = (X_branch1[:train_nk, :], X_branch2[:train_nk, :], X_trunk_train), Is[:train_nk, :]
    Xs_test, Is_test = (X_branch1[train_nk:, :], X_branch2[train_nk:, :], X_trunk_test), Is[train_nk:, :]
    return Xs_train, Is_train, Xs_test, Is_test, Gs_train, Gs_test, train_nk


def setup_data(problem, nxx, nyy, nzz, nPhi_, nTheta_, num_func, PATH = "../../data/pool_fire_2d"):
    """
    Load the npz dataset of the pool fire problem.

    Parameters:
        problem (str): "2D".
        nxx, nyy, nzz (int): Number of collocation points on each spatial dimension (resolutions).
        nPhi_, nTheta_(int): Number of angles following OpenFOAM definition.
        num_func (int): Number of input functions.

    Returns:
        (X_branch1_train, X_branch2_train, X_trunk_train), Is_train, (X_branch1_test, X_branch2_test, X_trunk_test), Is_test, Gs_train, Gs_test
    """
    assert problem == "2D"
    nx = nxx*nyy
    nk = num_func
    data_train = np.load("{}/rte{}_pool_{}_{}_train.npz".format(PATH, problem.lower(), nx, nk))
    data_test = np.load("{}/rte{}_pool_{}_{}_test.npz".format(PATH, problem.lower(), nx, nk))
    Gs_train = np.load("{}/rte{}_pool_{}_{}_Gtrain.npz".format(PATH, problem.lower(), nx, nk))['G']
    Gs_test = np.load("{}/rte{}_pool_{}_{}_Gtest.npz".format(PATH, problem.lower(), nx, nk))['G']
    print(f"Loaded datasets data_train, data_test, Gs_train and Gs_test for {problem.lower()} problem with {nx} points and {nk} input functions.")

    Xs_train, Is_train = (data_train["X_branch1"], data_train["X_branch2"], data_train["X_trunk"]), data_train["I"]
    Xs_test, Is_test = (data_test["X_branch1"], data_test["X_branch2"], data_test["X_trunk"]), data_test["I"]
    return Xs_train, Is_train, Xs_test, Is_test, Gs_train, Gs_test


def preprocess_data(nktrain, nktest, Xs_train, Is_train, Xs_test, Is_test, isPCA=False, n_pca=31):
    (X_branch1_train, X_branch2_train, X_trunk_train), Is_train, (X_branch1_test, X_branch2_test, X_trunk_test), Is_test = Xs_train, Is_train, Xs_test, Is_test
    X_train, I_train, X_test, I_test = (X_branch1_train[:nktrain, :], X_branch2_train[:nktrain, :], X_trunk_train[:]), Is_train[:nktrain, :],(X_branch1_test[:nktest, :], X_branch2_test[:nktest, :], X_trunk_test[:]), Is_test[:nktest, :]
    print(X_train[1].shape, X_test[1].shape, I_train.shape, I_test.shape)
    X_train, I_train, X_test, I_test, T_scaler, k_scaler, scaler = data_preprocess(X_train, I_train, X_test, I_test, scale_type="constant")
    if isPCA:
        X_train, I_train, X_test, I_test = perform_pca(X_train, I_train, X_test, I_test, n_pca)
    return X_train, I_train, X_test, I_test, T_scaler, k_scaler, scaler


class QuadrupleCartesianProd(Data):
    """Cartesian Product input data format for MIONet architecture.

    This dataset can be used with the network ``MIONetCartesianProd`` for operator
    learning.

    Args:
        X_train: A tuple of three NumPy arrays. The first element has the shape (`N1`,
            `dim1`), the second element has the shape (`N1`, `dim2`), and the third
            element has the shape (`N2`, `dim3`).
        y_train: A NumPy array of shape (`N1`, `N2`).
    """

    def __init__(self, X_train, y_train, X_test, y_test):
        self.train_x, self.train_y = X_train, y_train
        self.test_x, self.test_y = X_test, y_test

        self.branch_sampler = BatchSampler(len(X_train[0]), shuffle=True)
        self.trunk_sampler = BatchSampler(len(X_train[2]), shuffle=True)

    def losses(self, targets, outputs, loss_fn, inputs, model, aux=None):
        return loss_fn(targets, outputs)

    def train_next_batch(self, batch_size=None):
        if batch_size is None:
            return self.train_x, self.train_y
        if not isinstance(batch_size, (tuple, list)):
            indices = self.branch_sampler.get_next(batch_size)
            return (
                self.train_x[0][indices],
                self.train_x[1][indices],
                self.train_x[2],
            ), self.train_y[indices]
        indices_branch = self.branch_sampler.get_next(batch_size[0])
        indices_trunk = self.trunk_sampler.get_next(batch_size[1])
        return (
            self.train_x[0][indices_branch],
            self.train_x[1][indices_branch],
            self.train_x[2][indices_trunk],
        ), self.train_y[indices_branch][:, indices_trunk]

    def test(self):
        return self.test_x, self.test_y


class MIONetCartesianProd(NN):
    """MIONet with two input functions for Cartesian product format."""

    def __init__(
        self,
        layer_sizes_branch1,
        layer_sizes_branch2,
        layer_sizes_trunk,
        activation,
        kernel_initializer,
        trunk_last_activation=False,
        merge_operation="mul",
        layer_sizes_merger=None,
        output_merge_operation="mul",
        layer_sizes_output_merger=None,
    ):
        super().__init__()

        if isinstance(activation, dict):
            self.activation_branch1 = activations.get(activation["branch1"])
            self.activation_branch2 = activations.get(activation["branch2"])
            self.activation_trunk = activations.get(activation["trunk"])
        else:
            self.activation_branch1 = (
                self.activation_branch2
            ) = self.activation_trunk = activations.get(activation)
        if callable(layer_sizes_branch1[1]):
            # User-defined network
            self.branch1 = layer_sizes_branch1[1]
        else:
            # Fully connected network
            self.branch1 = FNN(
                layer_sizes_branch1, self.activation_branch1, kernel_initializer
            )
        if callable(layer_sizes_branch2[1]):
            # User-defined network
            self.branch2 = layer_sizes_branch2[1]
        else:
            # Fully connected network
            self.branch2 = FNN(
                layer_sizes_branch2, self.activation_branch2, kernel_initializer
            )
        if layer_sizes_merger is not None:
            self.activation_merger = activations.get(activation["merger"])
            if callable(layer_sizes_merger[1]):
                # User-defined network
                self.merger = layer_sizes_merger[1]
            else:
                # Fully connected network
                self.merger = FNN(
                    layer_sizes_merger, self.activation_merger, kernel_initializer
                )
        else:
            self.merger = None
        if layer_sizes_output_merger is not None:
            self.activation_output_merger = activations.get(activation["output merger"])
            if callable(layer_sizes_output_merger[1]):
                # User-defined network
                self.output_merger = layer_sizes_output_merger[1]
            else:
                # Fully connected network
                self.output_merger = FNN(
                    layer_sizes_output_merger,
                    self.activation_output_merger,
                    kernel_initializer,
                )
        else:
            self.output_merger = None
        
        if callable(layer_sizes_trunk[1]):
            # User-defined network
            self.trunk = layer_sizes_trunk[1]
        else:
            # Fully connected network
            self.trunk = FNN(layer_sizes_trunk, self.activation_trunk, kernel_initializer)
        
        self.b = torch.nn.parameter.Parameter(torch.tensor(0.0))
        self.trunk_last_activation = trunk_last_activation
        self.merge_operation = merge_operation
        self.output_merge_operation = output_merge_operation

    def forward(self, inputs):
        x_func1 = inputs[0]
        x_func2 = inputs[1]
        x_loc = inputs[2]
        # Branch net to encode the input function
        y_func1 = self.branch1(x_func1)
        y_func2 = self.branch2(x_func2)
        if self.merge_operation == "cat":
            x_merger = torch.cat((y_func1, y_func2), 1)
        else:
            if y_func1.shape[-1] != y_func2.shape[-1]:
                raise AssertionError(
                    "Output sizes of branch1 net and branch2 net do not match."
                )
            if self.merge_operation == "add":
                x_merger = y_func1 + y_func2
            elif self.merge_operation == "mul":
                x_merger = torch.mul(y_func1, y_func2)
            else:
                raise NotImplementedError(
                    f"{self.merge_operation} operation to be implimented"
                )
        # Optional merger net
        if self.merger is not None:
            y_func = self.merger(x_merger)
        else:
            y_func = x_merger
        # Trunk net to encode the domain of the output function
        if self._input_transform is not None:
            x_loc = self._input_transform(x_loc)
        y_loc = self.trunk(x_loc)
        if self.trunk_last_activation:
            y_loc = self.activation_trunk(y_loc)
        # Dot product
        if y_func.shape[-1] != y_loc.shape[-1]:
            raise AssertionError(
                "Output sizes of merger net and trunk net do not match."
            )
        # output merger net
        if self.output_merger is None:
            y = torch.einsum("ip,jp->ij", y_func, y_loc)
        else:
            y_func = y_func[:, None, :]
            y_loc = y_loc[None, :]
            if self.output_merge_operation == "mul":
                y = torch.mul(y_func, y_loc)
            elif self.output_merge_operation == "add":
                y = y_func + y_loc
            elif self.output_merge_operation == "cat":
                y_func = y_func.repeat(1, y_loc.shape[1], 1)
                y_loc = y_loc.repeat(y_func.shape[0], 1, 1)
                y = torch.cat((y_func, y_loc), dim=2)
            shape0 = y.shape[0]
            shape1 = y.shape[1]
            y = y.reshape(shape0 * shape1, -1)
            y = self.output_merger(y)
            y = y.reshape(shape0, shape1)
        # Add bias
        y += self.b
        if self._output_transform is not None:
            y = self._output_transform(inputs, y)
        return y


def compute_G_from_I_uniform_weights(I, ns, npoints):
    """Incident radiation G = sum_k I_k * 4pi/ns."""
    N = I.shape[0]
    I_reshaped = I.reshape(N, ns, npoints)
    weight_k = (4 * np.pi) / ns
    G = np.sum(I_reshaped, axis=1) * weight_k
    return G


def _ssim_minmax(true, pred, nxx, nyy):
    # Both fields are normalized by the min/max of the reference field.
    img1 = torch.from_numpy(true.reshape((1, 1, nxx, nyy)))
    img2 = torch.from_numpy(pred.reshape((1, 1, nxx, nyy)))
    min_val, max_val = img1.min(), img1.max()
    return ssim((img1 - min_val) / (max_val - min_val), (img2 - min_val) / (max_val - min_val)).numpy()


def test_2d(model, X_test, I_test, scaler, nxx=151, nyy=151, ns=16):
    """L2 relative errors and SSIM of I and G on the whole test set (Table 1)."""
    nx = nxx*nyy
    pred_test, test_errors = [], []
    with torch.no_grad():
        for i in range(len(I_test)):
            predictions = model.predict((X_test[0][i:i+1], X_test[1][i:i+1], X_test[-1]))
            test_errors.append(dde.metrics.mean_l2_relative_error(I_test[i:i+1], predictions))
            pred_test.append(predictions)
    I_pred = np.concatenate(pred_test)*scaler
    I_true = I_test*scaler
    ssims = [_ssim_minmax(I_true[i, nx*s:nx*(s+1)], I_pred[i, nx*s:nx*(s+1)], nxx, nyy)
             for s in range(ns) for i in range(len(I_test))]
    print("Mean l2 relative error of testing I:", np.mean(test_errors))
    print("Mean SSIM of testing I:", np.mean(ssims))

    Gs_pred = compute_G_from_I_uniform_weights(I_pred, ns, nx)
    Gs_true = compute_G_from_I_uniform_weights(I_true, ns, nx)
    G_ssims = [_ssim_minmax(Gs_true[i], Gs_pred[i], nxx, nyy) for i in range(len(Gs_true))]
    print("Mean l2 relative error of testing G:", dde.metrics.mean_l2_relative_error(Gs_true, Gs_pred))
    print("Mean SSIM of testing G:", np.mean(G_ssims))
    return I_pred, Gs_pred


# 2D SSIM, adapted from https://github.com/Po-Hsun-Su/pytorch-ssim
def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()

def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window

def _ssim(img1, img2, window, window_size, channel, size_average = True):
    mu1 = F.conv2d(img1, window, padding = window_size//2, groups = channel)
    mu2 = F.conv2d(img2, window, padding = window_size//2, groups = channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1*mu2

    sigma1_sq = F.conv2d(img1*img1, window, padding = window_size//2, groups = channel) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding = window_size//2, groups = channel) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding = window_size//2, groups = channel) - mu1_mu2

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)

def ssim(img1, img2, window_size = 11, size_average = True):
    (_, channel, _, _) = img1.size()
    window = create_window(window_size, channel)
    
    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)
    
    return _ssim(img1, img2, window, window_size, channel, size_average)


def count_model_params(model):
    """Returns the number of trainable parameters of a PyTorch model.

    Returns (n_deepxde, n_real): n_deepxde follows deepxde's ``num_trainable_parameters``
    (one complex entry counts as one parameter; the numbers reported in the paper),
    n_real counts one complex entry as two real parameters.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    return sum(p.numel() for p in params), sum(p.numel() * 2 if p.is_complex() else p.numel() for p in params)


class Logger(object):
    """Write stdout to both the terminal and a log file."""
    def __init__(self, filename="Default.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        sys.stdout = self.terminal
        self.log.close()
