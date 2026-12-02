"""MIONet-KAN for the 2D pool fire (Section 4.1, Table 1).

    python pool_fire_2d_mionet_kan.py          # train and test
    python pool_fire_2d_mionet_kan.py restore  # test only
"""
import os
import sys
from datetime import datetime
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import deepxde as dde
from utils import MIONetCartesianProd, QuadrupleCartesianProd, preprocess_data, resplit_data, setup_data, test_2d, count_model_params, Logger
from kan import KANNet

PATH = "../../data/pool_fire_2d"
MODEL_PATH = "./model"
LOG_PATH = "./logs"


class BranchCNN2D(nn.Module):
    def __init__(self, H, W, out_dim=256, c0=32):
        super().__init__()
        self.H, self.W = H, W
        c_last = 8 * c0 - 10
        self.conv = nn.Sequential(
            nn.Conv2d(1, c0, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(c0, c0, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(c0, 2 * c0, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(2 * c0, 2 * c0, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(2 * c0, 4 * c0, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(4 * c0, 4 * c0, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(4 * c0, c_last, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(c_last, out_dim)

    def forward(self, x):
        # x: (B, H*W)
        B = x.shape[0]
        x = x.view(B, 1, self.H, self.W)
        x = self.conv(x)
        x = x.view(B, -1)
        return self.fc(x)


def deeponet_2d_cnn(X_train, I_train, X_test, I_test,
                     isRestore=False,
                     model_restore_path = f"{MODEL_PATH}/model2d_pool_cnn_kan-300000.pt",
                     model_save_path = f"{MODEL_PATH}/model2d_pool_cnn_kan",
                     output_dir = f"{LOG_PATH}/history",
                     activation = ["relu", "relu", "swish"],
                     batch_b = 16,
                     batch_t = 151**2,
                     n = 256,
                     m = 18,
                     iterations = 300000,
                     optimizer ="adam"):
    nsk, nst = X_train[0].shape[-1], X_train[1].shape[-1]
    dim_x = X_train[-1].shape[-1]
    print("Activation functions: ", activation)
    for i in range(len(activation)):
        if activation[i] == "gelu":
            activation[i] = torch.nn.GELU()
        elif activation[i] == "swish":
            activation[i] = torch.nn.SiLU()

    data = QuadrupleCartesianProd(X_train, I_train, X_test, I_test)

    trunk_net = KANNet(layers_hidden=[dim_x, m, m, n],
                       grid_min = -1,
                       grid_max = 1,
                       num_grids = 50,
                       use_base_update = True,
                       use_layernorm = False,
                       base_activation = F.silu,
                       spline_weight_init_scale = 0.01)
    X_trunk_layers = [None,trunk_net]
    H = math.isqrt(nsk)
    W = math.isqrt(nst)
    assert H * H == nsk and W * W == nst, "Branch input is not a square grid"
    X_branch1_layers = [None, BranchCNN2D(H, H, out_dim=n)]
    X_branch2_layers = [None, BranchCNN2D(W, W, out_dim=n)]
    output_merger_layers = [n, n, 1]

    net = MIONetCartesianProd(
            X_branch1_layers,
            X_branch2_layers,
            X_trunk_layers,
            {"branch1": activation[0], "branch2": activation[1], "trunk": activation[2], "output merger": activation[2]},
            "Glorot normal",
            merge_operation="add",
            trunk_last_activation=True,
            layer_sizes_merger=None,
            output_merge_operation="mul",
            layer_sizes_output_merger=output_merger_layers,
        )
    print("# Parameters (deepxde, real):", count_model_params(net))

    def output_transform(inputs, outputs):
        return outputs**2

    net.apply_output_transform(output_transform)

    if optimizer=="adam":
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, amsgrad=True)
    model2d = dde.Model(data, net)
    model2d.compile(optimizer, decay=("inverse time", max(1, iterations // 100), 1e-3), metrics=["l2 relative error"])
    if isRestore:
        model2d.restore(model_restore_path)
        print("Model restored from: ", model_restore_path)
    else:
        print("Batch size of branch and trunk:", (batch_b, batch_t), ", Optimizer:", optimizer, ", #Iterations:", iterations)
        losshistory, train_state = model2d.train(iterations=iterations, batch_size=(batch_b, batch_t), display_every=500, model_save_path=model_save_path)
        dde.utils.save_loss_history(losshistory, f"{output_dir}/{model_save_path.split('/')[-1]}_loss.dat")
    return model2d


def main(isRestore=False):
    problem = "2D"
    nPhi_, nTheta_ = 4, 0
    nxx, nyy, nzz = 151, 151, 0
    num_func = 5000
    nktrain, nktest = 4500, 500
    n = 256
    m = 18

    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(f"{LOG_PATH}/history", exist_ok=True)
    logger = Logger(f"{LOG_PATH}/log_mionet_kan_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log")
    sys.stdout = logger

    Xs_train, Is_train, Xs_test, Is_test, Gs_train, Gs_test = setup_data(problem, nxx, nyy, nzz, nPhi_, nTheta_, num_func, PATH=PATH)
    Xs_train, Is_train, Xs_test, Is_test, Gs_train, Gs_test, train_nk = resplit_data(Xs_train, Is_train, Xs_test, Is_test, Gs_train, Gs_test, ratio=0.9)
    assert train_nk == nktrain
    X_train, I_train, X_test, I_test, T_scaler, k_scaler, scaler = preprocess_data(nktrain, nktest, Xs_train, Is_train, Xs_test, Is_test, isPCA=False)

    # 20 test samples monitor the training; all 500 are used for testing.
    model = deeponet_2d_cnn(X_train, I_train, (X_test[0][:20], X_test[1][:20], X_test[2]), I_test[:20],
                     isRestore=isRestore,
                     model_restore_path = f"{MODEL_PATH}/model2d_pool_cnn_kan_{n}-300000.pt",
                     model_save_path = f"{MODEL_PATH}/model2d_pool_cnn_kan_{n}",
                     batch_b = 16,
                     batch_t = 151**2,
                     n = n, m = m,
                     iterations = 300000)
    test_2d(model, X_test, I_test, scaler, nxx, nyy)
    logger.close()


if __name__ == "__main__":
    main(isRestore = len(sys.argv) > 1 and sys.argv[1] == "restore")
