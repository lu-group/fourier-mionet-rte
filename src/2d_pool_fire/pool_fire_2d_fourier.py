"""Fourier-MIONet for the 2D pool fire (Section 4.1, Table 1).

    python pool_fire_2d_fourier.py          # train and test
    python pool_fire_2d_fourier.py restore  # test only
"""
import os
import sys
from datetime import datetime
import numpy as np
import deepxde as dde
from utils import preprocess_data, resplit_data, setup_data, test_2d, Logger
from fourier_model import deeponet_2d_fourier

dde.backend.set_default_backend('pytorch')
dde.config.disable_xla_jit()

PATH = "../../data/pool_fire_2d"
MODEL_PATH = "./model"
LOG_PATH = "./logs"


def main(isRestore=False):
    problem = "2D"
    nPhi_, nTheta_ = 4, 0
    nxx, nyy, nzz = 151, 151, 0
    num_func = 5000
    nktrain, nktest = 4500, 500
    n = 32

    os.makedirs(MODEL_PATH, exist_ok=True)
    os.makedirs(f"{LOG_PATH}/history", exist_ok=True)
    logger = Logger(f"{LOG_PATH}/log_fourier_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log")
    sys.stdout = logger

    Xs_train, Is_train, Xs_test, Is_test, Gs_train, Gs_test = setup_data(problem, nxx, nyy, nzz, nPhi_, nTheta_, num_func, PATH=PATH)
    Xs_train, Is_train, Xs_test, Is_test, Gs_train, Gs_test, train_nk = resplit_data(Xs_train, Is_train, Xs_test, Is_test, Gs_train, Gs_test, ratio=0.9)
    assert train_nk == nktrain
    X_train, I_train, X_test, I_test, T_scaler, k_scaler, scaler = preprocess_data(nktrain, nktest, Xs_train, Is_train, Xs_test, Is_test, isPCA=False)
    # Branch inputs: 151 x 151 images; trunk input: 16 angles.
    X_train = (X_train[0].reshape((nktrain, nxx, nyy, 1)), X_train[1].reshape((nktrain, nxx, nyy, 1)), np.unique(X_train[-1][:, -1]).reshape((-1, 1)))
    X_test = (X_test[0].reshape((nktest, nxx, nyy, 1)), X_test[1].reshape((nktest, nxx, nyy, 1)), np.unique(X_test[-1][:, -1]).reshape((-1, 1)))

    # 20 test samples monitor the training; all 500 are used for testing.
    model = deeponet_2d_fourier(X_train, I_train, (X_test[0][:20], X_test[1][:20], X_test[2]), I_test[:20],
                     isRestore=isRestore,
                     model_restore_path = f"{MODEL_PATH}/model2d_pool_fourier_{n}-300000.pt",
                     model_save_path = f"{MODEL_PATH}/model2d_pool_fourier_{n}",
                     output_dir = f"{LOG_PATH}/history",
                     activation = "swish",
                     batch_b = 4,
                     n = n,
                     iterations = 300000)
    test_2d(model, X_test, I_test, scaler, nxx, nyy)
    logger.close()


if __name__ == "__main__":
    main(isRestore = len(sys.argv) > 1 and sys.argv[1] == "restore")
