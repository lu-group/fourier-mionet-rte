"""Fourier-MIONet of one refinement level for the fixed-HRR McCaffrey fires (Section 4.2)."""
import torch
import deepxde as dde
from fourier_mionet3d import QuadrupleCartesianProd, fourier_mionet_3d
from utils import count_model_params

MODEL_PATH = "./model"
LOG_PATH = "./logs"


def deeponet_3d_fourier(X_train, I_train, X_test, I_test, level="four", hrr="58",
                     isRestore=False,
                     model_restore_path = f"{MODEL_PATH}/model58_fourier_four_32_8_8_2-300000.pt",
                     model_save_path = f"{MODEL_PATH}/model58_fourier_four_32_8_8_2",
                     output_dir = f"{LOG_PATH}/history",
                     activation = "swish",
                     batch_b = 16,
                     n = 32,
                     modes1=8, modes2=8, modes3=8, nblocks=2,
                     iterations = 300000,
                     optimizer ="adam"):
    data = QuadrupleCartesianProd(X_train, I_train, X_test, I_test)
    print(data.train_x[0].shape, data.train_x[1].shape, data.train_x[-1].shape, data.train_y.shape, data.test_y.shape)
    net = fourier_mionet_3d(level, n, modes1, modes2, modes3, nblocks, activation)
    print("# Parameters (deepxde, real):", count_model_params(net))

    if optimizer=="adam":
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    model = dde.Model(data, net)
    model.compile(optimizer, decay=("inverse time", max(1, iterations // 1000), 1e-1), metrics=["l2 relative error"])
    if isRestore:
        model.restore(model_restore_path, device=None if torch.cuda.is_available() else "cpu")
        print("Model restored from: ", model_restore_path)
    else:
        print("Batch size of branch:", batch_b, ", Optimizer:", optimizer, ", #Iterations:", iterations)
        # Checkpoints are selected by the training loss, not the test set.
        checkpointer = dde.callbacks.ModelCheckpoint(model_save_path, save_better_only=True, period=2000)
        losshistory, train_state = model.train(iterations=iterations, batch_size=batch_b, display_every=500, callbacks=[checkpointer], model_save_path=model_save_path)
        dde.utils.save_loss_history(losshistory, f"{output_dir}/{model_save_path.split('/')[-1]}_loss.dat")
    return model
